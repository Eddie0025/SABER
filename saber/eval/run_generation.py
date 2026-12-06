import os
import json
import argparse
import logging
import time
from saber.specialist import SpecialistEngine
from saber.sentinel import SentinelVerifier
from saber.config import DOMAIN_SYSTEM_PROMPTS
from saber.eval.benchmarks import (
    load_gpqa, load_healthbench_hard, load_financebenchmark, load_cybench
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SABER_Gen")


def run_saber_generation(benchmark_name: str, domain: str, num_samples: int = None):
    logger.info("==========================================================")
    logger.info(f"🚀 STAGE 1: FULL SABER GENERATION PASS ({benchmark_name.upper()})")
    logger.info(f"Domain Adapter: {domain} | Samples: {'ALL' if num_samples is None else num_samples}")
    logger.info(f"Pipeline: System Prompt + KB Retrieval + Specialist Adapter + Repetition Penalty")
    logger.info("==========================================================")

    # 1. Load dataset
    if benchmark_name.lower() == "gpqa":
        samples = load_gpqa(num_samples)
    elif benchmark_name.lower() in ["healthbench_hard", "healthbench"]:
        samples = load_healthbench_hard(num_samples)
    elif benchmark_name.lower() in ["financebenchmark", "financebench"]:
        samples = load_financebenchmark(num_samples)
    elif benchmark_name.lower() == "cybench":
        samples = load_cybench(num_samples)
    else:
        logger.error(f"Unknown benchmark: {benchmark_name}")
        return

    if not samples:
        logger.error("No samples loaded.")
        return

    # 2. Load SABER specialist engine + pre-activate domain
    engine = SpecialistEngine()
    engine.load_base_model()
    if domain:
        engine.set_domain(domain)

    # 3. Initialize Sentinel for KB retrieval
    sentinel = SentinelVerifier()
    
    # Test KB availability
    kb_test = sentinel.retrieve(domain, "test query", top_k=1)
    if kb_test:
        logger.info(f"✅ Sentinel KB loaded for domain '{domain}' — retrieval active")
    else:
        logger.info(f"⚠️ No KB found for domain '{domain}' — running without KB retrieval")

    # 4. Get domain system prompt
    system_prompt = DOMAIN_SYSTEM_PROMPTS.get(domain, f"You are a {domain} AI specialist.")
    logger.info(f"System prompt: {system_prompt[:80]}...")

    total = len(samples)
    results_record = []
    os.makedirs("results", exist_ok=True)
    out_path = f"results/raw_predictions_{benchmark_name}.json"

    # Resume from existing if present
    start_idx = 0
    if os.path.exists(out_path):
        try:
            with open(out_path, "r") as f:
                existing = json.load(f)
                if len(existing) > 0 and len(existing) < total:
                    results_record = existing
                    start_idx = len(existing)
                    logger.info(f"Resuming from sample {start_idx + 1}/{total}...")
        except Exception:
            pass

    for idx in range(start_idx, total):
        sample = samples[idx]
        prompt = sample["prompt"]
        ground_truth = sample.get("correct", "")
        reference = sample.get("reference", "")
        raw_q = sample.get("raw_question", prompt)
        q_id = sample.get("question_id", f"sample_{idx}")

        sample_start = time.time()

        try:
            # === FULL SABER PIPELINE ===
            
            # Step 1: Sentinel KB Retrieval — inject relevant domain knowledge
            kb_passages = sentinel.retrieve(domain, raw_q, top_k=3, threshold=0.3)
            
            # Step 2: Build augmented prompt with KB context + system prompt
            augmented_prompt = prompt
            if kb_passages:
                kb_context = "\n\n".join([f"[Reference {i+1}]: {p}" for i, p in enumerate(kb_passages)])
                augmented_prompt = (
                    f"The following reference knowledge may be relevant:\n{kb_context}\n\n"
                    f"Now answer the following question using the references above if helpful, "
                    f"but rely on your own expert reasoning.\n\n{prompt}"
                )
            
            # Step 3: Generate with system prompt + specialist adapter + repetition penalty
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": augmented_prompt}
            ]
            response = engine.generate(
                messages=messages,
                max_new_tokens=2048,
                temperature=0.1
            )
            
            # Step 4: Extract thinking trace if present
            thinking = ""
            if "<think>" in response and "</think>" in response:
                parts = response.split("</think>")
                thinking = parts[0].replace("<think>", "").strip()
                response = parts[1].strip()

            elapsed = time.time() - sample_start

            record = {
                "question_id": q_id,
                "raw_question": raw_q,
                "prompt": prompt,
                "ground_truth": ground_truth,
                "reference": reference,
                "rubrics": sample.get("rubrics", []),
                "thinking": thinking,
                "model_response": response,
                "kb_passages_used": len(kb_passages),
                "latency_sec": round(elapsed, 2)
            }
            results_record.append(record)
            kb_tag = f"+{len(kb_passages)}KB" if kb_passages else "noKB"
            logger.info(f"[{idx+1}/{total}] Generated {q_id} in {elapsed:.2f}s ({domain} {kb_tag})")

        except Exception as e:
            elapsed = time.time() - sample_start
            logger.error(f"Error on sample {idx+1}: {e}")
            record = {
                "question_id": q_id,
                "raw_question": raw_q,
                "prompt": prompt,
                "ground_truth": ground_truth,
                "reference": reference,
                "rubrics": sample.get("rubrics", []),
                "error": str(e),
                "model_response": "",
                "kb_passages_used": 0,
                "latency_sec": round(elapsed, 2)
            }
            results_record.append(record)

        # Save progress every 10 samples
        if (idx + 1) % 10 == 0 or (idx + 1) == total:
            with open(out_path, "w") as f:
                json.dump(results_record, f, indent=2)
            logger.info(f"💾 Checkpoint saved: {len(results_record)}/{total} samples -> {out_path}")

    logger.info("==========================================================")
    logger.info(f"✅ STAGE 1 COMPLETE for {benchmark_name.upper()}!")
    logger.info(f"Total Generated: {len(results_record)} / {total}")
    logger.info(f"Predictions saved to: {out_path}")
    logger.info("Unloading SABER from memory now...")
    logger.info("==========================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SABER Stage 1: Full Pipeline Generation Pass")
    parser.add_argument("--benchmark", type=str, required=True,
                        choices=["gpqa", "healthbench_hard", "financebenchmark", "cybench"],
                        help="Benchmark to generate answers for")
    parser.add_argument("--domain", type=str, required=True, help="Domain adapter (medical, finance, science, cybersecurity)")
    parser.add_argument("--samples", type=int, default=None, help="Number of samples (default: None for all)")
    parser.add_argument("--all", action="store_true", help="Run full dataset")
    args = parser.parse_args()

    num_samples = None if (args.all or args.samples in [None, 0]) else args.samples
    run_saber_generation(args.benchmark, args.domain, num_samples)
