import os
import json
import logging
import argparse
from datetime import datetime
from saber.eval.run_eval import run_evaluation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SABER_Suite")

BENCHMARK_ROSTER = [
    {"name": "healthbench_hard", "domain": "medical", "label": "HealthBench Hard (Clinical)"},
    {"name": "financebenchmark", "domain": "finance", "label": "FinanceBenchmark (SEC 10-K)"},
    {"name": "cybench", "domain": "cybersecurity", "label": "CYbench (Cybersecurity)"},
    {"name": "gpqa", "domain": "science", "label": "GPQA Diamond (Graduate Science)"},
]

def generate_latex_table(results_dir: str = "results"):
    """Compiles all metadata JSON files into a publication-ready LaTeX table."""
    latex_rows = []
    markdown_rows = []

    for item in BENCHMARK_ROSTER:
        meta_path = os.path.join(results_dir, f"eval_{item['name']}_metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
                acc = meta.get("accuracy_pct", 0.0)
                se = meta.get("std_error_pct", 0.0)
                samples = meta.get("total_samples", 0)
                lat = meta.get("avg_latency_sec", 0.0)
                
                latex_rows.append(f"    {item['label']} & {samples} & \\textbf{{{acc:.2f}\\%}} & $\\pm {se:.2f}\\%$ & {lat:.2f}s \\\\")
                markdown_rows.append(f"| **{item['label']}** | {samples} | **{acc:.2f}%** | $\\pm {se:.2f}\\%$ | {lat:.2f}s |")

    latex_content = """% SABER Academic Benchmark Results Table
\\begin{table}[htbp]
\\centering
\\small
\\caption{Evaluation of Full SABER across standardized domain-specific benchmarks using Prometheus 2 (4-bit) offline rubric judge and CoT reasoning.}
\\label{tab:saber_eval_results}
\\begin{tabular}{lcccc}
\\toprule
\\textbf{Benchmark} & \\textbf{Samples} & \\textbf{Accuracy} & \\textbf{Std. Error (SE)} & \\textbf{Avg. Latency} \\\\
\\midrule
""" + "\n".join(latex_rows) + """
\\bottomrule
\\end{tabular}
\\end{table}
"""

    with open(os.path.join(results_dir, "results_table.tex"), "w") as f:
        f.write(latex_content)

    markdown_content = f"""# 📊 SABER Academic Benchmark Results Summary
*Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*

| Benchmark | Total Samples | Accuracy | Std. Error | Avg. Latency |
|---|---|---|---|---|
""" + "\n".join(markdown_rows) + "\n"

    with open(os.path.join(results_dir, "results_summary.md"), "w") as f:
        f.write(markdown_content)

    logger.info("✅ LaTeX and Markdown results tables generated in results/")

def run_all_benchmarks(samples_per_bench: int = None, judge_type: str = "prometheus"):
    logger.info("=====================================================")
    logger.info("🚀 LAUNCHING FULL ACADEMIC BENCHMARK SUITE FOR SABER")
    logger.info(f"Judge: {judge_type} | Samples: {'ALL' if samples_per_bench is None else samples_per_bench}")
    logger.info("=====================================================")

    for item in BENCHMARK_ROSTER:
        logger.info(f"\n▶ Running {item['label']}...")
        run_evaluation(
            benchmark_name=item["name"],
            domain=item["domain"],
            num_samples=samples_per_bench,
            judge_type=judge_type
        )

    generate_latex_table()
    logger.info("\n🎉 Full Benchmark Suite Execution Complete! Tables saved in results/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SABER Full Benchmark Suite")
    parser.add_argument("--samples", type=int, default=None, help="Samples per benchmark (default: None for full datasets)")
    parser.add_argument("--judge", type=str, default="prometheus", choices=["prometheus", "nemotron"], help="Judge model (default: prometheus)")
    args = parser.parse_args()

    run_all_benchmarks(args.samples, args.judge)
