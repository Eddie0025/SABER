import os
import sys
import gc
import logging
import torch
import time
import json
import uuid
import re
import threading
from typing import List, Dict, Optional, Generator, Callable
from transformers import AutoModelForCausalLM, AutoTokenizer

import saber.config as saber_config
from saber.config import (
    BASE_MODEL, SPECIALIST_DOMAINS, DOMAIN_SYSTEM_PROMPTS,
    INFERENCE_DTYPE, DEFAULT_MAX_NEW_TOKENS, DEFAULT_THINKING_MAX_TOKENS,
    DEFAULT_TEMPERATURE, DEFAULT_TOP_P
)

logger = logging.getLogger("SABER_SpecialistEngine")

MLX_AVAILABLE = False


class LoopMonitor:
    """Universal, domain-agnostic loop monitor for a single generation call."""
    
    # Absolute limits (apply to ALL specialists)
    MAX_TOTAL_TOOL_CALLS = 12       # Hard cap on combined Sentinel/Calc usage
    MAX_CONSECUTIVE_FAILURES = 3    # Stop querying after N consecutive "Not found" responses
    MAX_THOUGHT_LOOPS = 4           # "Wait, let me check" repetitions before intervention
    MAX_THOUGHT_ESCALATIONS = 3     # Times we try Sentinel before forcing an answer
    TOKEN_LOOP_CHECK_INTERVAL = 20  # Only run regex every N tokens
    
    def __init__(self):
        self.total_tool_calls = 0
        self.consecutive_failures = 0
        self.thought_loop_count = 0
        self.thought_escalations = 0
        self.token_count = 0
    
    def on_tool_call(self, success: bool, tool_name: str = "") -> str:
        if tool_name == "CALC":
            return "CONTINUE"

        self.total_tool_calls += 1
        
        if self.total_tool_calls >= self.MAX_TOTAL_TOOL_CALLS:
            return "FORCE_ANSWER"
        
        if success:
            self.consecutive_failures = 0
            return "CONTINUE"
        else:
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.MAX_CONSECUTIVE_FAILURES:
                return "STOP_QUERYING"
            return "CONTINUE"
    
    def on_thought_loop(self) -> str:
        self.thought_loop_count += 1
        self.thought_escalations += 1
        
        if self.thought_escalations >= self.MAX_THOUGHT_ESCALATIONS:
            return "FORCE_ANSWER"
        return "TRY_SENTINEL"
    
    def should_check_token_loop(self) -> bool:
        self.token_count += 1
        return self.token_count % self.TOKEN_LOOP_CHECK_INTERVAL == 0


class SpecialistEngine:
    """
    Core SABER inference engine.
    
    Supports:
    - MLX 4-bit (Apple Silicon Metal GPU acceleration - ultra-lightweight ~4.5GB VRAM)
    - PyTorch (CUDA / Apple Silicon MPS / CPU)
    
    Keeps the Qwen2.5-7B-Instruct base model resident and dynamically hot-swaps
    Base Model specialist adapters.
    """

    def __init__(self, use_4bit: bool = True):
        self.use_4bit = use_4bit
        self.model = None
        self.tokenizer = None
        self.current_domain: Optional[str] = None
        self.backend = "torch"  # "mlx" or "torch"
        self.device = "cpu"
        self.sentinel = None
        self.access_mode = "hybrid"  # "autonomous" | "hybrid" | "restricted"
        
        # HITL Threading state
        self.tool_event = threading.Event()
        self.tool_action_result = None
        self.abort_flag = False
        self.generate_lock = threading.Lock()

    def _extract_stuck_topic(self, text: str, consecutive_loops: int = 0) -> str:
        """
        Extract the topic the model is struggling with from its thought trace.
        Uses universal NLP patterns instead of domain-specific heuristics.
        """
        import re
        
        last_1000 = text[-1000:] if len(text) > 1000 else text
        
        # 1. Primary explicit extraction
        patterns = [
            r'(?:I need to (?:check|verify|recall|find|know|look up|confirm))\s+(?:the\s+)?(.{10,60}?)(?:\.|,|\?|!|\n|$)',
            r'(?:details|definition|value|score|criteria|mechanism|formula|equation)\s+(?:for|of|involving)\s+(?:the\s+)?(.{10,60}?)(?:\.|,|\?|!|\n|$)',
            r'(?:CVE|CVSS|vulnerability|exploit)\s+(?:for|of)\s+(?:the\s+)?(.{10,60}?)(?:\.|,|\?|!|\n|$)',
        ]
        
        for pattern in patterns:
            matches = list(re.finditer(pattern, last_1000, re.IGNORECASE))
            if matches:
                match = matches[-1]
                topic = match.group(1).strip()
                topic = re.sub(r'[^a-zA-Z0-9\s\-]', '', topic)
                
                if consecutive_loops > 0:
                    preceding_text = last_1000[:match.start()]
                    words = re.findall(r'\b\w+\b', preceding_text)
                    num_words = consecutive_loops * 2
                    if words:
                        topic = " ".join(words[-num_words:]) + " " + topic
                return topic

        # 2. Universal Fallback
        fallback_match = re.search(
            r'(?:about|regarding|for|of|called|named|known as)\s+(?:the\s+)?(.{8,60}?)(?:\.|,|\?|!|\n|$)',
            last_1000[-300:], re.IGNORECASE
        )
        if fallback_match:
            return fallback_match.group(1).strip()
            
        return ""

    def load_base_model(self, model_id: Optional[str] = None):
        """Load the base Qwen model into GPU/VRAM. Called once at startup."""
        if self.model is not None:
            logger.info("Base model already loaded.")
            return

        # Check if Apple Silicon + 4-bit MLX is available
        if self.use_4bit and torch.backends.mps.is_available():
            try:
                from mlx_lm import load as mlx_load
                self.backend = "mlx"
                mlx_model_id = model_id or saber_config.MLX_MODEL_ID
                logger.info(f"🚀 Loading SABER in 4-bit Metal (MLX) mode from {mlx_model_id}...")
                res = mlx_load(mlx_model_id)
                self.model, self.tokenizer = res[0], res[1]
                logger.info("✅ 4-bit MLX base model loaded successfully onto Apple Silicon GPU.")
                return
            except Exception as e:
                logger.warning(f"MLX 4-bit load encountered: {e}. Falling back to PyTorch MPS/CUDA.")

        # PyTorch Backend
        self.backend = "torch"
        if torch.cuda.is_available():
            self.device = "cuda"
            dtype = torch.bfloat16
        elif torch.backends.mps.is_available():
            self.device = "mps"
            dtype = torch.float16
        else:
            self.device = "cpu"
            dtype = torch.float32

        logger.info(f"Loading PyTorch base model {BASE_MODEL} on {self.device} ({dtype})...")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=dtype,
            device_map="auto" if self.device != "mps" else None,
        )
        if self.device == "mps":
            self.model.to("mps")
        self.model.eval()
        logger.info("Base model loaded successfully.")

    def set_domain(self, domain: str):
        """Set the active domain for Sentinel lookups."""
        if domain not in SPECIALIST_DOMAINS:
            logger.warning(f"Unknown domain: {domain}. Available: {SPECIALIST_DOMAINS}")
        self.current_domain = domain
        logger.info(f"Active domain set to '{domain}'.")

    def set_access_mode(self, mode: str):
        """Set tool access mode: 'autonomous', 'hybrid', or 'restricted'."""
        if mode not in ("autonomous", "hybrid", "restricted"):
            raise ValueError(f"Invalid access_mode: {mode}")
        self.access_mode = mode
        logger.info(f"Tool access mode set to '{mode}'.")

    def _request_hitl_approval(
        self,
        tool_name: str,
        command: str,
        stream_callback: Optional[Callable[[str], None]] = None,
        content: Optional[str] = None,
    ) -> str:
        """Enforce access_mode ('autonomous', 'hybrid', 'restricted') and request HITL approval when needed."""
        if self.access_mode == "restricted":
            logger.info(f"Denied {tool_name} tool call (access_mode='restricted').")
            return "deny"

        if self.access_mode == "autonomous":
            return "allow"

        # Hybrid mode: free reads, prompt before any modifications (WRITE / BASH)
        if self.access_mode == "hybrid" and tool_name == "READ":
            return "allow"

        if stream_callback is not None:
            payload = {"type": "tool_request", "tool": tool_name, "command": command}
            if content is not None:
                payload["content"] = content
            stream_callback(json.dumps(payload))

            self.tool_event.clear()
            self.tool_action_result = None
            self.tool_event.wait()

            if self.abort_flag:
                return "abort"
            return self.tool_action_result or "deny"

        if sys.stdin is not None and sys.stdin.isatty():
            try:
                ans = input(f"\n[SABER HITL] Allow {tool_name} ({command})? [y/N]: ").strip().lower()
                return "allow" if ans in ("y", "yes") else "deny"
            except (EOFError, KeyboardInterrupt):
                return "deny"

        logger.warning(f"Auto-denying {tool_name} tool call: no UI stream_callback or interactive TTY.")
        return "deny"

    def _iter_backend_tokens(
        self,
        prompt_text: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Generator[str, None, None]:
        """Yield generated text chunks uniformly from either MLX or PyTorch."""
        if self.backend == "mlx":
            from mlx_lm import stream_generate
            try:
                from mlx_lm.sample_utils import make_sampler
                sampler = make_sampler(temp=temperature if temperature > 0 else 0.0)
            except Exception:
                sampler = None

            kwargs = {"sampler": sampler} if sampler else {}
            for resp in stream_generate(
                self.model, self.tokenizer, prompt_text, max_tokens=max_new_tokens, **kwargs
            ):
                yield getattr(resp, "text", str(resp))
            return

        from transformers import TextIteratorStreamer
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=top_p if temperature > 0 else None,
            streamer=streamer,
        )
        thread = threading.Thread(target=self._torch_generate_worker, args=(gen_kwargs,), daemon=True)
        thread.start()
        for chunk in streamer:
            if chunk:
                yield chunk
        thread.join(timeout=1.0)

    def _torch_generate_worker(self, gen_kwargs: dict):
        with torch.no_grad():
            self.model.generate(**gen_kwargs)

    @staticmethod
    def _extract_think_parts(text: str) -> tuple:
        """Split a model response into (thinking, answer), supporting Qwen3's prompt-opened <think>."""
        if "</think>" in text:
            before, after = text.split("</think>", 1)
            return before.replace("<think>", "").strip(), after.strip()
        if "<think>" in text:
            return text.replace("<think>", "").strip(), ""
        return "", text.strip()

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        system_prompt: Optional[str] = None,
        thinking_mode: bool = False,
        cot_tracker = None,
        chain_id: Optional[str] = None,
        stream_callback = None,
        quiet: bool = False,
    ) -> str:
        """
        Generate a response using the currently active model.
        
        Args:
            messages: List of {"role": ..., "content": ...} dicts.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling threshold.
            system_prompt: Optional system prompt to prepend.
            thinking_mode: Whether to enable extended token generation and `<think>` trace parsing.
            cot_tracker: Optional CoTMaintainer instance to log reasoning steps natively.
            chain_id: Active chain ID for the cot_tracker.
            stream_callback: Optional callable to receive generated token strings in real-time.
            quiet: If True, suppress stdout token printing when stream_callback is None.
        """
        if self.model is None:
            raise RuntimeError("Base model not loaded. Call load_base_model() first.")

        # Inject system prompt if provided and not already in messages
        if system_prompt and (not messages or messages[0]["role"] != "system"):
            messages = [{"role": "system", "content": system_prompt}] + messages

        # Use extended token limit for thinking mode
        if thinking_mode:
            max_new_tokens = max(max_new_tokens, DEFAULT_THINKING_MAX_TOKENS)

        # Apply chat template with Qwen3 thinking mode support
        try:
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=thinking_mode
            )
        except TypeError:
            # Fallback for models that don't support enable_thinking kwarg
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        with self.generate_lock:
            self.abort_flag = False
            monitor = LoopMonitor()
            full_response = ""
            current_prompt_text = prompt_text

            if thinking_mode and stream_callback and "<think>" in prompt_text:
                stream_callback("<think>\n")

            while max_new_tokens > 0 and not self.abort_flag:
                response = ""
                try:
                    for text in self._iter_backend_tokens(
                        current_prompt_text, max_new_tokens, temperature, top_p
                    ):
                        if self.abort_flag:
                            break
                        response += text
                        if stream_callback:
                            stream_callback(text)
                        elif not quiet:
                            print(text, end='', flush=True)

                        # --- Generalized Token Loop Detector ---
                        if len(response) > 60 and monitor.should_check_token_loop():
                            if re.search(r'(.{1,15})\1{8,}$', response[-100:]):
                                if not quiet:
                                    print("\n[System: Token repetition loop detected. Forcing break.]", flush=True)
                                response += "\n[System: Token loop detected. Terminating thought process and forcing final answer.]\n</think>\nFinal Answer: "
                                break

                        # Break immediately once a full tool call is formed
                        if "<<CALC:" in response and ">>" in response.split("<<CALC:")[-1]:
                            break
                        if "<<SENTINEL:" in response and ">>" in response.split("<<SENTINEL:")[-1]:
                            break
                        if "<<BASH:" in response and ">>" in response.split("<<BASH:")[-1]:
                            break
                        if "<<READ:" in response and ">>" in response.split("<<READ:")[-1]:
                            break
                        if "<<WRITE:" in response and "<<END_WRITE>>" in response:
                            break

                        # --- Hallucinated Tool Response Detection ---
                        hallucination_patterns = [
                            r'\[Sentinel:\s*Verified\s*Fact:',
                            r'\[Result:\s*\d',
                            r'\[System:\s*CALC\s*Tool\s*returned',
                        ]
                        hallucinated = False
                        for _hp in hallucination_patterns:
                            _hm = re.search(_hp, response)
                            if _hm:
                                halluc_start = _hm.start()
                                hallucinated_text = response[halluc_start:]
                                response = response[:halluc_start].rstrip()

                                pre_text = response[-300:] if len(response) > 300 else response
                                sentinel_match = re.search(r'<<SENTINEL:\s*(.*?)>>', pre_text)
                                calc_match = re.search(r'<<CALC:\s*(.*?)>>', pre_text)

                                if not (sentinel_match or calc_match):
                                    if 'Sentinel' in hallucinated_text or 'Verified Fact' in hallucinated_text:
                                        fact_match = re.search(r'Verified\s*Fact:\s*(.+?)[\]\n]', hallucinated_text)
                                        if fact_match:
                                            query = fact_match.group(1).strip()[:80]
                                        else:
                                            query = self._extract_stuck_topic(response) or "exact value needed"
                                        response += f"\n<<SENTINEL: {query}>>\n"
                                    else:
                                        calc_expr_match = re.search(r'[\d.e+\-*/^()]+', hallucinated_text)
                                        if calc_expr_match:
                                            response += f"\n<<CALC: {calc_expr_match.group(0)}>>\n"
                                hallucinated = True
                                break
                        if hallucinated:
                            break

                        # --- Thought Loop Detection ---
                        if monitor.should_check_token_loop():
                            last_500_chars = response[-500:] if len(response) > 500 else response
                            wait_hits = len(re.findall(r'(?:Wait,|Wait\b|let me (?:check|think|recall|verify|reconsider))', last_500_chars, re.IGNORECASE))

                            if wait_hits >= 6:
                                action_loop = monitor.on_thought_loop()
                                logger.warning(f"Thought loop detected ({wait_hits} hits). Action: {action_loop}")

                                if action_loop == "FORCE_ANSWER":
                                    logger.warning("Maximum thought loops reached! Forcing Final Answer.")
                                    closing = "\n</think>\n" if thinking_mode and "</think>" not in (full_response + response) else "\n"
                                    if stream_callback and closing.strip():
                                        stream_callback(closing)
                                    response += closing
                                    break

                                topic = self._extract_stuck_topic(response, consecutive_loops=monitor.thought_loop_count)
                                if topic:
                                    response += f"\n\nI realize I keep going in circles. Let me use the SENTINEL tool to look this up.\n<<SENTINEL: {topic}>>\n"
                                else:
                                    response += "\n\nI realize I keep going in circles. Let me use the SENTINEL tool.\n<<SENTINEL: the exact details of the concept I am analyzing>>\n"
                                break

                except Exception as e:
                    logger.error(f"Stream generation error ({self.backend}): {e}")
                    break

                if self.abort_flag:
                    full_response += response
                    break

                # Apply tool execution
                is_tool_call = False
                action = "CONTINUE"

                if "<<CALC:" in response:
                    match = re.search(r'<<CALC:(.*?)>>', response)
                    if match:
                        is_tool_call = True
                        expr = match.group(1)
                        truncated_response = response[:match.end()]
                        try:
                            from saber.tools.calculator import calculate
                            result = calculate(expr)
                            success = not str(result).startswith("Error:")
                        except Exception as e:
                            result = f"Error: {str(e)}"
                            success = False

                        injection = truncated_response + f"\n[Result: {result}]\n"
                        full_response += injection
                        current_prompt_text += injection
                        max_new_tokens -= int(len(injection) / 4)
                        action = monitor.on_tool_call(success, tool_name="CALC")

                elif "<<SENTINEL:" in response:
                    match = re.search(r'<<SENTINEL:(.*?)>>', response)
                    if match:
                        is_tool_call = True
                        query = match.group(1).strip()
                        truncated_response = response[:match.end()]

                        try:
                            if getattr(self, 'sentinel', None) is None:
                                from saber.sentinel import SentinelVerifier
                                self.sentinel = SentinelVerifier()
                            domain = self.current_domain if self.current_domain else "generic"
                            fact = self.sentinel.inline_search(domain, query)

                            if fact == "Fact not found in KB or online.":
                                result = "Verified Fact: Not found. DO NOT GUESS. You must state you are missing the formula or try a different query."
                                success = False
                            else:
                                result = f"Verified Fact: {fact}"
                                success = True
                        except Exception as e:
                            logger.error(f"Sentinel inline error: {e}")
                            result = f"Error: {str(e)}"
                            success = False

                        injection = truncated_response + f"\n[Sentinel: {result}]\n"
                        action = monitor.on_tool_call(success)
                        if action == "STOP_QUERYING":
                            logger.warning("Native tool loop detected (Sentinel failed). Breaking stream.")
                            injection += "\n[System: Sentinel Tool returned: Maximum query retries reached. Stop querying and proceed with what you know.]\n"

                        full_response += injection
                        current_prompt_text += injection
                        max_new_tokens -= int(len(injection) / 4)

                elif "<<BASH:" in response:
                    match = re.search(r'<<BASH:(.*?)>>', response)
                    if match:
                        is_tool_call = True
                        command = match.group(1).strip()
                        truncated_response = response[:match.end()]
                        decision = self._request_hitl_approval("BASH", command, stream_callback)
                        if decision == "abort":
                            full_response += truncated_response
                            break
                        if decision == "allow":
                            try:
                                from saber.tools.workspace import execute_bash
                                result = execute_bash(command)
                                success = not str(result).startswith("Error:")
                            except Exception as e:
                                result = f"Error: {str(e)}"
                                success = False
                        else:
                            result = "Error: User denied permission to execute this tool. Ask the user how to proceed or try an alternative approach."
                            success = False

                        injection = truncated_response + f"\n[System: BASH Tool returned:\n{result}\n]\n"
                        full_response += injection
                        current_prompt_text += injection
                        max_new_tokens -= int(len(injection) / 4)
                        action = monitor.on_tool_call(success, tool_name="BASH")

                elif "<<READ:" in response:
                    match = re.search(r'<<READ:(.*?)>>', response)
                    if match:
                        is_tool_call = True
                        filepath = match.group(1).strip()
                        truncated_response = response[:match.end()]
                        decision = self._request_hitl_approval("READ", filepath, stream_callback)
                        if decision == "abort":
                            full_response += truncated_response
                            break
                        if decision == "allow":
                            try:
                                from saber.tools.workspace import read_file
                                result = read_file(filepath)
                                success = not str(result).startswith("Error:")
                            except Exception as e:
                                result = f"Error: {str(e)}"
                                success = False
                        else:
                            result = "Error: User denied permission to read this file."
                            success = False

                        if len(result) > 4000:
                            result = result[:4000] + "\n...[TRUNCATED_DUE_TO_LENGTH]"

                        injection = truncated_response + f"\n[System: READ Tool returned:\n{result}\n]\n"
                        full_response += injection
                        current_prompt_text += injection
                        max_new_tokens -= int(len(injection) / 4)
                        action = monitor.on_tool_call(success, tool_name="READ")

                elif "<<WRITE:" in response:
                    match = re.search(r'<<WRITE:(.*?)>>\s*(.*?)\s*<<END_WRITE>>', response, re.DOTALL)
                    if match:
                        is_tool_call = True
                        filepath = match.group(1).strip()
                        content = match.group(2)
                        truncated_response = response[:match.end()]
                        decision = self._request_hitl_approval("WRITE", filepath, stream_callback, content=content)
                        if decision == "abort":
                            full_response += truncated_response
                            break
                        if decision == "allow":
                            try:
                                from saber.tools.workspace import write_file
                                result = write_file(filepath, content)
                                success = not str(result).startswith("Error:")
                            except Exception as e:
                                result = f"Error: {str(e)}"
                                success = False
                        else:
                            result = "Error: User denied permission to write to this file."
                            success = False

                        injection = truncated_response + f"\n[System: WRITE Tool returned: {result}]\n"
                        full_response += injection
                        current_prompt_text += injection
                        max_new_tokens -= int(len(injection) / 4)
                        action = monitor.on_tool_call(success, tool_name="WRITE")

                if is_tool_call:
                    if action == "FORCE_ANSWER":
                        full_response += "\n[System: Maximum tool calls reached. Forcing Final Answer.]\n</think>\nFinal Answer: "
                        break
                    if max_new_tokens <= 0:
                        break
                    continue

                # No tool call made, text generation finished normally
                full_response += response
                break

            response = full_response.strip()

            # Extract think block and log to CoT if tracker provided
            if thinking_mode:
                thinking, answer = self._extract_think_parts(response)
                if cot_tracker and chain_id:
                    cot_tracker.add_step(chain_id, "ANALYZE", thinking if thinking else "No reasoning trace", confidence=0.9)
                    cot_tracker.add_step(chain_id, "CONCLUDE", answer[:200] if answer else "TRUNCATED", confidence=1.0)
                if thinking:
                    response = f"<think>\n{thinking}\n</think>\n{answer}".strip()
                else:
                    response = answer

            return response

    def generate_bare(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        quiet: bool = False,
        stream_callback = None,
    ) -> str:
        """Generate using the base model."""
        return self.generate(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            quiet=quiet,
            stream_callback=stream_callback,
        )

    def generate_for_domain(
        self,
        domain: str,
        messages: List[Dict[str, str]],
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> str:
        """Convenience: set domain, inject system prompt, generate, return."""
        self.set_domain(domain)
        system_prompt = DOMAIN_SYSTEM_PROMPTS.get(domain, f"You are a {domain} AI specialist.")
        return self.generate(messages, max_new_tokens=max_new_tokens, system_prompt=system_prompt)

    def shutdown(self):
        """Release all GPU memory."""
        logger.info("Shutting down SpecialistEngine...")
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        gc.collect()
        if self.backend == "mlx":
            try:
                import mlx.core as mx
                mx.metal.clear_cache()
            except Exception:
                pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Engine shut down. GPU memory released.")
