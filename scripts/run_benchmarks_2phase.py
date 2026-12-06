#!/usr/bin/env python3
"""
SABER 2-Phase Unified Benchmark Runner (v2 — Qwen3 + Model-Agnostic)

Bypasses the Orchestrator entirely. Uses SpecialistEngine directly:
- No domain classifier (we already know the domain)
- No KB injection (model reasons on its own)
- Thinking mode enabled (Qwen3 <think> blocks)
- Post-generation Sentinel fact-checking & correction

Phase 1: Generate answers (Qwen3-8B with thinking mode)
Phase 2: Grade (regex for MCQ, Prometheus for open-ended)
Phase 3: Print combined results table
"""

import os
import gc
import json
import time
import math
import re
import argparse
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("SABER_Suite")

BENCHMARKS = [
    {"name": "cybench", "domain": "cybersecurity", "label": "CYbench (Cybersecurity)", "type": "mcq"},
]

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def phase_1_generation(num_samples=None):
    """
    PHASE 1: Direct engine generation — NO orchestrator, NO KB injection.
    
    Pipeline per question:
    1. System prompt + user question -> Qwen3 with thinking_mode=True
    2. Parse <think> trace from response
    3. Sentinel fact-check the response against KB
    4. If contradiction found -> ask model to correct that specific claim
    5. Save to checkpoint
    """
    logger.info("=" * 60)
    logger.info("🚀 PHASE 1: DIRECT GENERATION (Qwen3 + Thinking Mode)")
    logger.info("   No Orchestrator | No KB Injection | Post-Gen Fact-Check")
    logger.info("=" * 60)
    
    from saber.specialist import SpecialistEngine
    from saber.sentinel import SentinelVerifier
    from saber.cot_maintainer import CoTMaintainer
    from saber.config import DOMAIN_SYSTEM_PROMPTS
    from saber.eval.benchmarks import load_gpqa, load_cybench, load_financebenchmark, load_healthbench_hard
    
    engine = SpecialistEngine()
    engine.load_base_model()
    sentinel = SentinelVerifier()
    cot = CoTMaintainer()
    
    for bench in BENCHMARKS:
        b_name = bench["name"]
        domain = bench["domain"]
        logger.info(f"\n--- Generating for {b_name.upper()} ({domain}) ---")
        
        # Load Dataset
        if b_name == "gpqa": samples = load_gpqa(num_samples)
        elif b_name == "cybench": samples = load_cybench(num_samples)
        elif b_name == "financebenchmark": samples = load_financebenchmark(num_samples)
        elif b_name == "healthbench_hard": samples = load_healthbench_hard(num_samples)
        else: continue
            
        if not samples:
            logger.warning(f"No samples for {b_name}. Skipping.")
            continue
            
        raw_out_path = os.path.join(RESULTS_DIR, f"raw_predictions_{b_name}.json")
        
        # Resume capability
        results = []
        start_idx = 0
        if os.path.exists(raw_out_path):
            try:
                with open(raw_out_path, "r") as f:
                    existing = json.load(f)
                    if len(existing) > 0 and len(existing) < len(samples):
                        results = existing
                        start_idx = len(existing)
                        logger.info(f"Resuming {b_name} from sample {start_idx + 1}/{len(samples)}...")
                    elif len(existing) >= len(samples):
                        logger.info(f"{b_name} already fully generated. Skipping.")
                        continue
            except Exception:
                pass

        # Get domain system prompt (model-agnostic)
        system_prompt = DOMAIN_SYSTEM_PROMPTS.get(domain, f"You are a {domain} AI specialist.")
        logger.info(f"System prompt: {system_prompt[:80]}...")

        total = len(samples)
        for i in range(start_idx, total):
            sample = samples[i]
            prompt = sample["prompt"]
            raw_q = sample.get("raw_question", prompt)
            
            start_t = time.time()
            try:
                # === STEP 1: Generate with native CoT logging ===
                chain_id = cot.begin_chain(domain, f"{b_name}_{i}")
                
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ]
                
                response = engine.generate(
                    messages=messages,
                    max_new_tokens=8192,
                    temperature=0.01,
                    thinking_mode=True,
                    cot_tracker=cot,
                    chain_id=chain_id
                )
                
                # Extract think trace again from response (since engine returns full response)
                thinking = ""
                if "<think>" in response:
                    if "</think>" in response:
                        parts = response.split("</think>", 1)
                        thinking = parts[0].replace("<think>", "").strip()
                        response = parts[1].strip()
                    else:
                        thinking = response.replace("<think>", "").strip()
                        response = ""
                
                # === STEP 2: Sentinel Fact-Check Pass ===
                fact_result = sentinel.fact_check(response, domain)
                
                corrections_made = 0
                if fact_result["status"] == "CONTRADICTION":
                    for flagged in fact_result["flagged_claims"]:
                        response = sentinel.correct_claim(response, flagged, engine)
                        corrections_made += 1
                        cot.add_step(chain_id, "EVALUATE", f"Sentinel corrected: {flagged['claim'][:50]}...", confidence=1.0)
                
                elapsed = time.time() - start_t
                
                record = {
                    "question_id": sample.get("question_id", f"{b_name}_{i}"),
                    "raw_question": raw_q,
                    "prompt": prompt,
                    "ground_truth": sample.get("correct", ""),
                    "reference": sample.get("reference", ""),
                    "thinking": thinking,
                    "model_response": response,
                    "fact_check_status": fact_result["status"],
                    "claims_checked": fact_result["claims_checked"],
                    "corrections_made": corrections_made,
                    "latency_sec": round(elapsed, 2)
                }
                results.append(record)
                
                fc_tag = f"FC:{fact_result['status']}"
                think_tag = f"think:{len(thinking)}c" if thinking else "no-think"
                logger.info(f"[{i+1}/{total}] Generated {b_name} in {elapsed:.1f}s ({think_tag} {fc_tag})")
                
            except Exception as e:
                elapsed = time.time() - start_t
                logger.error(f"Failed sample {i+1}: {e}")
                results.append({
                    "error": str(e), "model_response": "", "latency_sec": round(elapsed, 2),
                    "fact_check_status": "ERROR", "claims_checked": 0, "corrections_made": 0
                })
                
            # Checkpoint every 10
            if (i + 1) % 10 == 0 or (i + 1) == total:
                with open(raw_out_path, "w") as f:
                    json.dump(results, f, indent=2)

    logger.info("\n✅ PHASE 1 COMPLETE. Unloading Qwen3 from memory...")
    del engine
    gc.collect()
    
    try:
        import mlx.core as mx
        mx.metal.clear_cache()
        logger.info("Cleared MLX Metal Memory Cache.")
    except ImportError:
        pass


def phase_2_grading():
    """PHASE 2: Grade all outputs — regex for MCQ, Prometheus for open-ended."""
    logger.info("\n" + "=" * 60)
    logger.info("⚖️ PHASE 2: GRADING")
    logger.info("=" * 60)
    
    prometheus_loaded = False
    
    for bench in BENCHMARKS:
        b_name = bench["name"]
        b_type = bench["type"]
        raw_out_path = os.path.join(RESULTS_DIR, f"raw_predictions_{b_name}.json")
        eval_out_path = os.path.join(RESULTS_DIR, f"eval_{b_name}_metadata.json")
        
        if not os.path.exists(raw_out_path):
            logger.warning(f"No raw predictions found for {b_name}. Skipping grading.")
            continue
            
        with open(raw_out_path, "r") as f:
            predictions = json.load(f)
            
        if not predictions:
            continue
            
        logger.info(f"Grading {b_name.upper()} ({len(predictions)} samples)...")
        
        correct = 0
        total = len(predictions)
        latencies = []
        thinking_count = 0
        fc_verified = 0
        fc_contradiction = 0
        
        for r in predictions:
            latencies.append(r.get("latency_sec", 0))
            if r.get("thinking"):
                thinking_count += 1
            if r.get("fact_check_status") == "VERIFIED":
                fc_verified += 1
            elif r.get("fact_check_status") == "CONTRADICTION":
                fc_contradiction += 1
                
            if "error" in r and r["error"]:
                continue
                
            if b_type == "mcq":
                gt = r.get("ground_truth", "").strip().upper()
                resp = r.get("model_response", "")
                m = re.search(r"Final Answer:\s*\**\s*([A-D])", resp, re.I)
                if not m:
                    m = re.findall(r"\b([A-D])\b", resp.upper())
                    pred = m[-1] if m else "?"
                else:
                    pred = m.group(1).upper()
                    
                if pred == gt:
                    correct += 1
            
            elif b_type == "open_ended":
                if not prometheus_loaded:
                    logger.info("Initializing Prometheus Judge...")
                    from saber.eval.prometheus_judge import evaluate_with_prometheus
                    prometheus_loaded = True
                    
                ref = r.get("reference", "")
                resp = r.get("model_response", "")
                raw_q = r.get("raw_question", "")
                
                judge_res = evaluate_with_prometheus(raw_q, ref, resp)
                score = judge_res.get("score_5", 1)
                
                if score >= 4:
                    correct += 1

        p = (correct / total) if total > 0 else 0
        accuracy = p * 100
        std_error = (math.sqrt((p * (1 - p)) / total) * 100) if total > 0 else 0.0
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
        
        metadata = {
            "benchmark": b_name.upper(),
            "label": bench["label"],
            "total_samples": total,
            "correct_samples": correct,
            "accuracy_pct": round(accuracy, 2),
            "std_error_pct": round(std_error, 2),
            "avg_latency_sec": round(avg_latency, 2),
            "thinking_traces": thinking_count,
            "fact_check_verified": fc_verified,
            "fact_check_contradictions": fc_contradiction,
        }
        
        with open(eval_out_path, "w") as f:
            json.dump(metadata, f, indent=2)
            
    if prometheus_loaded:
        logger.info("Unloading Prometheus...")
        gc.collect()
        try:
            import mlx.core as mx
            mx.metal.clear_cache()
        except ImportError:
            pass


def phase_3_reporting():
    """PHASE 3: Print combined results table."""
    logger.info("\n" + "=" * 60)
    logger.info("📊 PHASE 3: FINAL COMBINED RESULTS")
    logger.info("=" * 60)
    
    md_rows = []
    
    print("\n" + "="*100)
    print(f"{'BENCHMARK':<35} | {'N':>5} | {'ACC':>7} | {'±SE':>7} | {'LAT':>6} | {'THINK':>5} | {'FC✓':>4} | {'FC✗':>4}")
    print("-" * 100)
    
    for bench in BENCHMARKS:
        b_name = bench["name"]
        eval_out_path = os.path.join(RESULTS_DIR, f"eval_{b_name}_metadata.json")
        
        if os.path.exists(eval_out_path):
            with open(eval_out_path, "r") as f:
                meta = json.load(f)
                lbl = meta['label']
                samp = meta['total_samples']
                acc = meta['accuracy_pct']
                se = meta['std_error_pct']
                lat = meta['avg_latency_sec']
                think = meta.get('thinking_traces', 0)
                fc_v = meta.get('fact_check_verified', 0)
                fc_c = meta.get('fact_check_contradictions', 0)
                
                print(f"{lbl:<35} | {samp:>5} | {acc:>6.2f}% | +/-{se:>5.2f}% | {lat:>5.1f}s | {think:>5} | {fc_v:>4} | {fc_c:>4}")
                md_rows.append(f"| **{lbl}** | {samp} | **{acc:.2f}%** | +/-{se:.2f}% | {lat:.2f}s | {think} | {fc_v} | {fc_c} |")
        else:
            print(f"{bench['label']:<35} | {'N/A':>5} | {'N/A':>7} | {'N/A':>7} | {'N/A':>6} | {'N/A':>5} | {'N/A':>4} | {'N/A':>4}")
            
    print("=" * 100 + "\n")
    
    md_content = "# SABER Benchmark Results (Qwen3-8B + Thinking Mode)\n"
    md_content += f"*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n"
    md_content += "*Model: mlx-community/Qwen3-8B-4bit | Thinking: Enabled | KB: Post-Gen Fact-Check Only*\n\n"
    md_content += "| Benchmark | N | Accuracy | Std. Error | Avg. Latency | Thinking | FC v | FC x |\n"
    md_content += "|---|---|---|---|---|---|---|---|\n"
    md_content += "\n".join(md_rows) + "\n"

    with open(os.path.join(RESULTS_DIR, "final_results_summary.md"), "w") as f:
        f.write(md_content)
        

def main():
    parser = argparse.ArgumentParser(description="SABER 2-Phase Benchmark Runner (v2 - Qwen3)")
    parser.add_argument("--samples", type=int, default=None, help="Num samples per benchmark")
    parser.add_argument("--skip-gen", action="store_true", help="Skip generation, just run grading")
    parser.add_argument("--skip-eval", action="store_true", help="Skip grading, just run generation")
    args = parser.parse_args()
    
    global BENCHMARKS
    original_benchmarks = list(BENCHMARKS)
    
    # Run the full pipeline (Phase 1 -> 2 -> 3) for EACH benchmark individually
    # This guarantees complete memory isolation and offloading between benchmarks.
    for bench in original_benchmarks:
        # Override the global list to just this one benchmark for the functions to use
        BENCHMARKS = [bench]
        
        logger.info(f"\n\n{'='*80}\nSTARTING FULL PIPELINE FOR: {bench['label'].upper()}\n{'='*80}")
        
        if not args.skip_gen:
            phase_1_generation(args.samples)
            
        if not args.skip_eval:
            phase_2_grading()
            
        # Optional memory scrub between phases/benchmarks
        gc.collect()
        try:
            import mlx.core as mx
            mx.metal.clear_cache()
        except ImportError:
            pass
            
    # Restore and run Phase 3 reporting for all of them together at the very end
    BENCHMARKS = original_benchmarks
    if not args.skip_eval:
        phase_3_reporting()

if __name__ == "__main__":
    main()
