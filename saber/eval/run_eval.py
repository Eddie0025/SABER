import os
import json
import argparse
import logging
import re
import time
import math
from datetime import datetime
from saber.specialist import SpecialistEngine
from saber.eval.benchmarks import (
    load_gpqa, load_medqa, load_healthbench_hard, load_financebenchmark, load_cybench
)
from saber.eval.llm_judge import evaluate_with_nemotron

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SABER_Eval")

def extract_answer(response: str):
    """
    Extracts the final answer letter from the model's response.
    Returns (predicted_letter, extraction_method)
    """
    match = re.search(r"Final Answer:\s*([A-D])", response, re.IGNORECASE)
    if match:
        return match.group(1).upper(), "regex_strict"
    
    # Fallback to last character that is A, B, C, D
    fallback_match = re.findall(r"\b([A-D])\b", response.upper())
    if fallback_match:
        return fallback_match[-1], "regex_fallback"
    return "UNKNOWN", "unparsed"

def run_evaluation(benchmark_name: str, domain: str, num_samples: int = None, judge_type: str = "prometheus"):
    logger.info(f"Starting evaluation on {benchmark_name} with domain '{domain}' (samples: {'ALL' if num_samples is None else num_samples}, judge: {judge_type})")
    
    is_judge_benchmark = benchmark_name.lower() in ["healthbench_hard", "financebenchmark", "financebench"]
    
    # Load dataset
    if benchmark_name.lower() == "gpqa":
        samples = load_gpqa(num_samples)
    elif benchmark_name.lower() in ["healthbench_hard", "healthbench"]:
        samples = load_healthbench_hard(num_samples)
    elif benchmark_name.lower() in ["financebenchmark", "financebench"]:
        samples = load_financebenchmark(num_samples)
    elif benchmark_name.lower() == "cybench":
        samples = load_cybench(num_samples)
    elif benchmark_name.lower() == "medqa":
        samples = load_medqa(num_samples)
    else:
        logger.error(f"Unknown benchmark: {benchmark_name}")
        return

    if not samples:
        logger.error("No samples loaded.")
        return

    api_key = os.environ.get("OPENROUTER_API_KEY", "")

    from saber.orchestrator import Orchestrator
    from saber.context import SessionContext

    # Initialize Full SABER Engine & Orchestrator
    engine = SpecialistEngine()
    engine.load_base_model()
    orchestrator = Orchestrator(engine)

    correct = 0
    total = len(samples)
    latencies = []
    
    results_record = []
    unparsed_or_failed = []

    os.makedirs("results", exist_ok=True)
    start_suite_time = time.time()

    for idx, sample in enumerate(samples):
        prompt = sample["prompt"]
        ground_truth = sample.get("correct", "")
        reference = sample.get("reference", "")
        q_id = sample.get("question_id", f"sample_{idx}")
        
        # New fresh session context for each benchmark question
        context = SessionContext()
        
        logger.info(f"--- [FULL SABER] Sample {idx+1}/{total} ({q_id}) ---")
        response = ""
        thinking = ""
        sample_start = time.time()
        try:
            # Process through the complete SABER Orchestrator pipeline
            thinking, response = orchestrator.process_with_thinking(prompt, context, sentinel_mode="1_sentinel")
            elapsed = time.time() - sample_start
            latencies.append(elapsed)
            
            if is_judge_benchmark:
                if judge_type == "prometheus":
                    from saber.eval.prometheus_judge import evaluate_with_prometheus
                    judge_res = evaluate_with_prometheus(
                        sample.get("raw_question", prompt),
                        reference,
                        response
                    )
                    score = judge_res.get("score_5", 1)
                    is_correct = judge_res.get("is_correct", False)
                    predicted = f"Score: {score}/5 ({judge_res.get('feedback', '')[:80]}...)"
                    method = "prometheus_judge"
                else:
                    # Use Nemotron Ultra LLM-as-a-judge
                    judge_res = evaluate_with_nemotron(
                        sample.get("raw_question", prompt),
                        reference,
                        response,
                        api_key
                    )
                    score = judge_res.get("score", 0)
                    reasoning = judge_res.get("reasoning", "")
                    is_correct = (score == 1)
                    predicted = f"Score: {score} ({reasoning[:80]}...)"
                    method = "nemotron_judge"
            else:
                # Multiple Choice Extraction
                predicted, method = extract_answer(response)
                is_correct = (predicted == ground_truth)
            
            if is_correct:
                correct += 1
                
            logger.info(f"Target: {ground_truth if ground_truth else reference[:50]} | Predicted: {predicted} | Correct: {is_correct} | Time: {elapsed:.2f}s")

            record = {
                "question_id": q_id,
                "prompt": prompt,
                "ground_truth": ground_truth,
                "reference": reference,
                "predicted": predicted,
                "extraction_method": method,
                "is_correct": is_correct,
                "latency_sec": round(elapsed, 2),
                "thinking": thinking,
                "full_response": response
            }
            results_record.append(record)

            if not is_correct or method == "unparsed":
                unparsed_or_failed.append(record)

        except Exception as e:
            elapsed = time.time() - sample_start
            logger.error(f"Failed generation for sample {idx}: {e}")
            fail_record = {
                "question_id": q_id,
                "prompt": prompt,
                "ground_truth": ground_truth,
                "error": str(e),
                "latency_sec": round(elapsed, 2),
                "is_correct": False
            }
            results_record.append(fail_record)
            unparsed_or_failed.append(fail_record)

        # Log grade after every 10 samples
        if (idx + 1) % 10 == 0 or (idx + 1) == total:
            current_acc = (correct / (idx + 1)) * 100
            logger.info(f"--- [PROGRESS] Completed {idx + 1}/{total} | Current Accuracy: {current_acc:.2f}% ({correct}/{idx + 1}) ---")

            # Intermediate save
            with open(f"results/eval_{benchmark_name}_full.json", "w") as f:
                json.dump(results_record, f, indent=2)
            with open(f"results/unparsed_or_failed_{benchmark_name}.json", "w") as f:
                json.dump(unparsed_or_failed, f, indent=2)

    total_time = time.time() - start_suite_time
    p = (correct / total) if total > 0 else 0
    accuracy = p * 100
    std_error = (math.sqrt((p * (1 - p)) / total) * 100) if total > 0 else 0.0
    ci_lower = max(0.0, accuracy - (1.96 * std_error))
    ci_upper = min(100.0, accuracy + (1.96 * std_error))
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    metadata = {
        "benchmark": benchmark_name.upper(),
        "domain_adapter": domain,
        "eval_timestamp": datetime.now().isoformat(),
        "architecture": "SABER (2-Tier Intent + Dynamic Base Model + Sentinel + CoT)",
        "base_model": __import__("saber.config", fromlist=["MLX_MODEL_ID"]).MLX_MODEL_ID,
        "judge_model": f"Prometheus-7b-v2.0-4bit" if judge_type == "prometheus" else "nvidia/nemotron-3-ultra-550b-a55b:free",
        "total_samples": total,
        "correct_samples": correct,
        "accuracy_pct": round(accuracy, 2),
        "std_error_pct": round(std_error, 2),
        "ci_95": [round(ci_lower, 2), round(ci_upper, 2)],
        "avg_latency_sec": round(avg_latency, 2),
        "total_duration_sec": round(total_time, 2)
    }

    with open(f"results/eval_{benchmark_name}_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("=========================================")
    logger.info(f"ACADEMIC EVALUATION REPORT: {benchmark_name.upper()}")
    logger.info(f"Architecture: Full SABER (Specialist: {domain})")
    logger.info(f"Total Evaluated: {total}")
    logger.info(f"Accuracy: {accuracy:.2f}% ± {std_error:.2f}% (95% CI: [{ci_lower:.2f}%, {ci_upper:.2f}%])")
    logger.info(f"Average Latency: {avg_latency:.2f}s/sample | Total Time: {total_time/60:.2f} min")
    logger.info(f"Full Dataset Results: results/eval_{benchmark_name}_full.json")
    logger.info(f"Metadata & Stats: results/eval_{benchmark_name}_metadata.json")
    logger.info(f"Failures for Review: results/unparsed_or_failed_{benchmark_name}.json")
    logger.info("=========================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SABER Publication-Grade Evaluator")
    parser.add_argument("--benchmark", type=str, required=True, 
                        choices=["gpqa", "medqa", "healthbench_hard", "financebenchmark", "financebench", "cybench", "swebench"], 
                        help="Benchmark to run")
    parser.add_argument("--domain", type=str, required=True, help="Domain adapter to load (e.g. medical, finance, science, cybersecurity, python)")
    parser.add_argument("--samples", type=int, default=None, help="Number of samples to evaluate (default: None for full dataset)")
    parser.add_argument("--all", action="store_true", help="Run the entire dataset")
    parser.add_argument("--judge", type=str, default="prometheus", choices=["prometheus", "nemotron"], help="Judge model to use for open-ended grading (default: prometheus)")
    args = parser.parse_args()

    num_samples = None if (args.all or args.samples in [None, 0]) else args.samples

    if args.benchmark in ["swebench"]:
        logger.warning(f"{args.benchmark} requires Docker sandbox evaluation. Use official swebench container harness.")
    else:
        run_evaluation(args.benchmark, args.domain, num_samples, judge_type=args.judge)
