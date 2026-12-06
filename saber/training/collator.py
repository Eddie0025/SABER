"""
Completion-Only Loss Collator for SABER Training Pipeline.
Masks prompt/instruction tokens with -100 so cross-entropy loss is strictly calculated
on the assistant's answer tokens.
Compatible with any transformers version and does not depend on deprecated or changing trl utilities.
"""

import logging
import torch
from typing import Any, Dict, List, Optional, Union
from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizerBase

logger = logging.getLogger("SABER_Collator")

# ChatML turn boundary where assistant response begins
CHATML_RESPONSE_TEMPLATE = "<|im_start|>assistant\n"
CHATML_INSTRUCTION_TEMPLATE = "<|im_start|>user\n"


class DataCollatorForCompletionOnlyLM(DataCollatorForLanguageModeling):
    """
    Data collator that masks all tokens prior to and including the response template
    with label -100, so cross-entropy loss only updates on assistant tokens.
    """
    def __init__(
        self,
        response_template: Union[str, List[int]],
        instruction_template: Optional[Union[str, List[int]]] = None,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        mlm: bool = False,
        ignore_index: int = -100,
        **kwargs: Any
    ):
        super().__init__(tokenizer=tokenizer, mlm=mlm, **kwargs)
        self.tokenizer = tokenizer
        self.ignore_index = ignore_index

        if isinstance(response_template, str):
            if tokenizer is None:
                raise ValueError("Tokenizer must be provided if response_template is a string")
            self.response_token_ids = self.tokenizer.encode(response_template, add_special_tokens=False)
        else:
            self.response_token_ids = response_template

        if instruction_template is not None:
            if isinstance(instruction_template, str):
                if tokenizer is None:
                    raise ValueError("Tokenizer must be provided if instruction_template is a string")
                self.instruction_token_ids = self.tokenizer.encode(instruction_template, add_special_tokens=False)
            else:
                self.instruction_token_ids = instruction_template
        else:
            self.instruction_token_ids = None

    def torch_call(self, examples: List[Union[List[int], Any, Dict[str, Any]]]) -> Dict[str, Any]:
        batch = super().torch_call(examples)
        if "labels" not in batch:
            labels = batch["input_ids"].clone()
        else:
            labels = batch["labels"].clone()

        response_len = len(self.response_token_ids)
        for i in range(len(examples)):
            input_ids = batch["input_ids"][i].tolist()
            response_start_idx = None

            # Find matching response template sequence
            for idx in range(len(input_ids) - response_len + 1):
                if input_ids[idx : idx + response_len] == self.response_token_ids:
                    response_start_idx = idx + response_len
                    break

            if response_start_idx is not None:
                # Mask prompt tokens with ignore_index
                labels[i, :response_start_idx] = self.ignore_index
            else:
                logger.warning(
                    f"Could not find response key in sequence for sample {i}. "
                    "Entire sequence masked to prevent prompt contamination."
                )
                labels[i, :] = self.ignore_index

        batch["labels"] = labels
        return batch


def get_completion_collator(
    tokenizer: PreTrainedTokenizerBase,
    response_template: str = CHATML_RESPONSE_TEMPLATE,
    instruction_template: Optional[str] = None,
    mlm: bool = False
) -> DataCollatorForCompletionOnlyLM:
    """
    Constructs a DataCollatorForCompletionOnlyLM using the given tokenizer
    and assistant response template.
    """
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({'pad_token': '<|pad|>'})

    return DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        instruction_template=instruction_template,
        tokenizer=tokenizer,
        mlm=mlm
    )


def verify_collator_masking(collator: DataCollatorForCompletionOnlyLM, tokenizer: PreTrainedTokenizerBase, sample_texts: List[str]) -> bool:
    """
    Verifies that tokens prior to the assistant response boundary are masked to -100.
    """
    success = True
    for idx, text in enumerate(sample_texts):
        encoded = tokenizer(text, return_tensors="pt")
        batch_input = [{"input_ids": encoded["input_ids"][0], "attention_mask": encoded["attention_mask"][0]}]
        collated = collator(batch_input)
        
        labels = collated["labels"][0]
        input_ids = collated["input_ids"][0]
        
        active_tokens = input_ids[labels != -100]
        decoded_loss_tokens = tokenizer.decode(active_tokens, skip_special_tokens=False)
        
        if "<|im_start|>user" in decoded_loss_tokens:
            logger.error(f"[Sample {idx}] Verification FAILED: User prompt leaked into loss tokens!")
            success = False
        else:
            logger.info(f"[Sample {idx}] Verification PASSED: Only completion tokens computed for loss.")
            
    return success
