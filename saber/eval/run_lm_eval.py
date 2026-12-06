import argparse
import sys
from lm_eval import evaluator, tasks, simple_evaluate
# Import the wrapper so it registers with lm_eval
import saber.eval.lm_eval_wrapper

def main():
    parser = argparse.ArgumentParser(description="Run lm-evaluation-harness with SABER")
    parser.add_argument("--domain", type=str, default="medical", help="SABER domain adapter to load (e.g., medical, science)")
    parser.add_argument("--tasks", type=str, required=True, help="Comma-separated list of lm_eval tasks (e.g., medqa_4options)")
    parser.add_argument("--num_fewshot", type=int, default=0, help="Number of few-shot examples")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of evaluation samples")
    
    args = parser.parse_args()

    print(f"Starting lm-evaluation-harness for task(s): {args.tasks}")
    print(f"Using SABER model wrapper with domain: {args.domain}")

    results = simple_evaluate(
        model="saber",
        model_args=f"domain={args.domain}",
        tasks=args.tasks.split(","),
        num_fewshot=args.num_fewshot,
        limit=args.limit,
    )
    
    print("\n\n================ EVALUATION RESULTS ================")
    
    # Simple print of results based on tasks
    for task_name, task_results in results["results"].items():
        print(f"\nTask: {task_name}")
        for metric, value in task_results.items():
            if not metric.endswith("_stderr"):
                if isinstance(value, float):
                    print(f"  {metric}: {value:.4f}")
                else:
                    print(f"  {metric}: {value}")

if __name__ == "__main__":
    main()
