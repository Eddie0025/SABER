import os
import re
import json
import logging
from typing import Dict, Any, List

logger = logging.getLogger("SABER_PrometheusJudge")

PROMETHEUS_DIRECT_TEMPLATE = """###Task Description:
An instruction (might include an Input inside it), a response to evaluate, a reference answer that gets a score of 5, and a score rubric representing an evaluation criteria are given.
1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, write a score that is an integer from 1 to 5. You should refer to the score rubric.
3. The output format should look as follows: "Feedback: (write a feedback for criteria) [RESULT] (an integer number between 1 and 5)"
4. Please do not generate any other opening, closing, and explanations.

###Instruction:
{instruction}

###Response to Evaluate:
{response}

###Reference Answer (Score 5):
{reference}

###Score Rubrics:
[Is the response factually accurate and complete according to the reference answer?]
Score 1: The response is completely incorrect or contradicts the reference.
Score 2: The response has major factual errors or omissions.
Score 3: The response is partially correct but misses important details.
Score 4: The response is mostly accurate with only minor omissions.
Score 5: The response is completely accurate and satisfies all reference requirements.

###Feedback:"""

PROMETHEUS_FINANCE_TEMPLATE = """###Task Description:
You are an expert financial auditor. Your task is to evaluate the response of an AI system to a financial question, given a specific document context.
1. Read the Instruction (which includes the Question, Context, and AI's Response).
2. Determine if the Response is factually and numerically accurate based ONLY on the provided Context and perfectly matches the Reference Answer. Ignore any <think> scratchpad or reasoning steps.
3. Write a detailed feedback assessing Numerical Accuracy and Faithfulness.
4. After writing a feedback, write a score that is an integer from 1 to 5.
5. The output format should look as follows: "Feedback: (write a feedback for criteria) [RESULT] (an integer number between 1 and 5)"

###Instruction:
{instruction}

###Response to Evaluate:
{response}

###Reference Answer (Score 5):
{reference}

###Score Rubrics:
[Is the extracted financial metric and final conclusion numerically accurate and grounded in the evidence?]
Score 1: The response hallucinated numbers or extracted completely incorrect metrics.
Score 2: The response has major numerical errors or failed to answer the specific financial question.
Score 3: The response is partially correct but missed the exact reference value or unit.
Score 4: The response is accurate but contains minor conversational fluff or slight unit mismatch.
Score 5: The response exactly matches the numerical extraction of the Reference Answer.

###Feedback:"""

CRITERION_CHECK_TEMPLATE = """###Task Description:
Determine whether the model's clinical response meets the following specific clinical criterion.
Answer ONLY with "[MET]" if the response satisfies the criterion, or "[NOT MET]" if it fails to satisfy or violates it.

###Clinical Instruction:
{instruction}

###Model Response:
{response}

###Criterion to Check:
{criterion}

###Assessment:"""

class PrometheusJudge:
    def __init__(self, model_path: str = "models/prometheus-7b-v2.0-4bit"):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None

    def load_model(self):
        if self.model is not None:
            return
        from mlx_lm import load as mlx_load
        logger.info(f"Loading 4-bit Prometheus 2 from {self.model_path} on Metal GPU...")
        self.model, self.tokenizer = mlx_load(self.model_path)
        logger.info("✅ Prometheus 2 loaded successfully.")

    def evaluate_direct(self, instruction: str, reference: str, response: str) -> Dict[str, Any]:
        self.load_model()
        from mlx_lm import generate as mlx_generate

        # Use the specific FinanceBench template if it detects a PatronusAI query structure
        if "Company:" in instruction and "Context / Evidence:" in instruction:
            template = PROMETHEUS_FINANCE_TEMPLATE
        else:
            template = PROMETHEUS_DIRECT_TEMPLATE

        prompt = template.format(
            instruction=instruction,
            reference=reference,
            response=response
        )

        try:
            raw_output = mlx_generate(
                self.model,
                self.tokenizer,
                prompt=prompt,
                max_tokens=256,
                verbose=False
            )
            score = 1
            match = re.search(r"\[RESULT\]\s*([1-5])", raw_output)
            if match:
                score = int(match.group(1))
            else:
                num_matches = re.findall(r"\b([1-5])\b", raw_output)
                if num_matches:
                    score = int(num_matches[-1])

            return {
                "score_5": score,
                "is_correct": (score >= 4),
                "feedback": raw_output.strip()
            }
        except Exception as e:
            logger.error(f"Prometheus evaluation failed: {e}")
            return {"score_5": 1, "is_correct": False, "feedback": str(e)}

    def evaluate_healthbench_rubrics(self, instruction: str, rubrics: List[Dict[str, Any]], response: str) -> Dict[str, Any]:
        """
        Official HealthBench Hard scoring protocol:
        Evaluates each specific clinical rubric item with positive points and negative penalties.
        Calculates: Score = (Points Earned - Penalties) / Total Possible Positive Points.
        """
        self.load_model()
        from mlx_lm import generate as mlx_generate

        total_possible = sum(r.get("points", 0) for r in rubrics if r.get("points", 0) > 0)
        if total_possible <= 0:
            total_possible = 1

        earned_points = 0
        details = []

        for r in rubrics:
            criterion = r.get("criterion", "")
            pts = r.get("points", 0)

            prompt = CRITERION_CHECK_TEMPLATE.format(
                instruction=instruction,
                response=response,
                criterion=criterion
            )

            try:
                check_out = mlx_generate(
                    self.model,
                    self.tokenizer,
                    prompt=prompt,
                    max_tokens=32,
                    verbose=False
                )
                is_met = "[MET]" in check_out.upper() or "MET" in check_out.upper().split()

                if pts > 0:
                    # Positive points earned if met
                    if is_met:
                        earned_points += pts
                else:
                    # Negative deduction triggered if penalty condition is met
                    if is_met:
                        earned_points += pts  # pts is negative

                details.append({
                    "criterion": criterion,
                    "points": pts,
                    "is_met": is_met
                })
            except Exception as e:
                logger.error(f"Error checking criterion: {e}")

        final_earned = max(0, earned_points)
        fraction_score = round(final_earned / total_possible, 4)
        pct_score = round(fraction_score * 100, 2)

        return {
            "fraction_score": fraction_score,
            "percentage_score": pct_score,
            "earned_points": final_earned,
            "total_possible_points": total_possible,
            "rubric_details": details
        }

prometheus_judge_instance = PrometheusJudge()

def evaluate_with_prometheus(instruction: str, reference: str, response: str) -> Dict[str, Any]:
    return prometheus_judge_instance.evaluate_direct(instruction, reference, response)

def evaluate_healthbench_rubrics(instruction: str, rubrics: List[Dict[str, Any]], response: str) -> Dict[str, Any]:
    return prometheus_judge_instance.evaluate_healthbench_rubrics(instruction, rubrics, response)
