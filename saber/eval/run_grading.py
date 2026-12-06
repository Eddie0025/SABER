import os
import json
import argparse
import logging
import re
import math
from datetime import datetime
from saber.eval.prometheus_judge import evaluate_with_prometheus, evaluate_healthbench_rubrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SABER_Grading")

def extract_answer(response: str):
    """Extracts MCQ letter A-D."""
    match = re.search(r"Final Answer:\s*([A-D])", response, re.IGNORECASE)
    if match:
        return match.group(1).upper(), "regex_strict"
    fallback_match = re.findall(r"\b([A-D])\b", response.upper())
    if fallback_match:
        return fallback_match[-1], "regex_fallback"
    return "UNKNOWN", "unparsed"

def run_offline_grading(benchmark_name: str, domain: str = "general"):
    in_path = f"results/raw_predictions_{benchmark_name}.json"
    if not os.path.exists(in_path):
        logger.error(f"Predictions file not found: {in_path}. Please run Stage 1 (run_generation.py) first.")
        return

    with open(in_path, "r") as f:
        predictions = json.load(f)

    logger.info("==========================================================")
    logger.info(f"🏛️ STAGE 2: OFFLINE PROMETHEUS 2 GRADING ({benchmark_name.upper()})")
    logger.info(f"Total Predictions to Grade: {len(predictions)}")
    logger.info("==========================================================")

    is_healthbench = benchmark_name.lower() in ["healthbench_hard", "healthbench"]
    is_finance = benchmark_name.lower() in ["financebenchmark", "financebench"]

    total_score_sum = 0.0
    correct = 0
    total = len(predictions)
    results_record = []
    unparsed_or_failed = []

    for idx, item in enumerate(predictions):
        q_id = item.get("question_id", f"sample_{idx}")
        raw_q = item.get("raw_question", "")
        reference = item.get("reference", "")
        rubrics = item.get("rubrics", [])
        ground_truth = item.get("ground_truth", "")
        model_response = item.get("model_response", "")

        if not model_response:
            is_correct = False
            predicted = "NO_RESPONSE"
            method = "error"
            score_frac = 0.0
        elif is_healthbench and rubrics:
            # Official HealthBench Hard multi-criteria point sum evaluation
            judge_res = evaluate_healthbench_rubrics(raw_q, rubrics, model_response)
            score_frac = judge_res.get("fraction_score", 0.0)
            pct = judge_res.get("percentage_score", 0.0)
            earned = judge_res.get("earned_points", 0)
            pos_total = judge_res.get("total_possible_points", 1)
            is_correct = (score_frac >= 0.5)  # threshold for categorical pass
            predicted = f"Score: {pct:.1f}% ({earned}/{pos_total} pts)"
            method = "prometheus_healthbench_rubrics"
            total_score_sum += score_frac
        elif is_finance:
            judge_res = evaluate_with_prometheus(raw_q, reference, model_response)
            score_5 = judge_res.get("score_5", 1)
            is_correct = judge_res.get("is_correct", False)
            score_frac = 1.0 if is_correct else 0.0
            predicted = f"Score: {score_5}/5"
            method = "prometheus_judge"
            total_score_sum += score_frac
        else:
            predicted, method = extract_answer(model_response)
            is_correct = (predicted == ground_truth)
            score_frac = 1.0 if is_correct else 0.0
            total_score_sum += score_frac

        if is_correct:
            correct += 1

        record = {
            **item,
            "predicted": predicted,
            "score_fraction": round(score_frac, 4),
            "extraction_method": method,
            "is_correct": is_correct
        }
        results_record.append(record)

        if not is_correct or method == "unparsed":
            unparsed_or_failed.append(record)

        if (idx + 1) % 10 == 0 or (idx + 1) == total:
            current_acc = (correct / (idx + 1)) * 100
            logger.info(f"--- [GRADING PROGRESS] {idx + 1}/{total} | Running Accuracy: {current_acc:.2f}% ({correct}/{idx + 1}) ---")

            with open(f"results/eval_{benchmark_name}_full.json", "w") as f:
                json.dump(results_record, f, indent=2)
            with open(f"results/unparsed_or_failed_{benchmark_name}.json", "w") as f:
                json.dump(unparsed_or_failed, f, indent=2)

    p = (correct / total) if total > 0 else 0
    accuracy = p * 100
    std_error = (math.sqrt((p * (1 - p)) / total) * 100) if total > 0 else 0.0
    ci_lower = max(0.0, accuracy - (1.96 * std_error))
    ci_upper = min(100.0, accuracy + (1.96 * std_error))

    metadata = {
        "benchmark": benchmark_name.upper(),
        "domain_adapter": domain,
        "eval_timestamp": datetime.now().isoformat(),
        "architecture": "SABER (2-Tier Intent + Dynamic Base Model + Sentinel + CoT)",
        "base_model": __import__("saber.config", fromlist=["MLX_MODEL_ID"]).MLX_MODEL_ID,
        "judge_model": "Prometheus-7b-v2.0-4bit",
        "total_samples": total,
        "correct_samples": correct,
        "accuracy_pct": round(accuracy, 2),
        "std_error_pct": round(std_error, 2),
        "ci_95": [round(ci_lower, 2), round(ci_upper, 2)]
    }

    with open(f"results/eval_{benchmark_name}_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("==========================================================")
    logger.info(f"FINAL ACADEMIC SCORE: {benchmark_name.upper()}")
    logger.info(f"Accuracy: {accuracy:.2f}% ± {std_error:.2f}% (95% CI: [{ci_lower:.2f}%, {ci_upper:.2f}%])")
    logger.info(f"Correct: {correct}/{total}")
    logger.info(f"Results saved to: results/eval_{benchmark_name}_full.json")
    logger.info(f"Failures saved to: results/unparsed_or_failed_{benchmark_name}.json")
    logger.info("==========================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SABER Stage 2: Offline Grading Pass")
    parser.add_argument("--benchmark", type=str, required=True,
                        choices=["gpqa", "healthbench_hard", "financebenchmark", "cybench"],
                        help="Benchmark to grade")
    parser.add_argument("--domain", type=str, default="general", help="Domain label for metadata")
    args = parser.parse_args()

    run_offline_grading(args.benchmark, args.domain)
