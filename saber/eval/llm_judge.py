import os
import argparse
import json
import logging
from openai import OpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SABER_LLM_Judge")

# Grading Rubric for Nemotron Ultra
RUBRIC = """
You are an expert academic evaluator. You are given a Question, a Reference Ground-Truth Answer, and a Model's Predicted Answer.
Your task is to determine if the Model's Predicted Answer is factually correct based ON THE REFERENCE ANSWER ONLY.

Guidelines:
1. If the benchmark requires a specific number, the model must provide that number.
2. If the model includes extra reasoning, that is fine, as long as the final conclusion matches the reference.
3. If the model contradicts the reference, it is incorrect.

Output ONLY a JSON object in this exact format, with no markdown formatting or other text:
{
    "score": 1, 
    "reasoning": "Brief explanation of why"
}
Output 1 if correct, and 0 if incorrect.
"""

def evaluate_with_nemotron(question: str, reference: str, prediction: str, api_key: str) -> dict:
    """Uses Nemotron Ultra via OpenRouter to grade the response."""
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    
    prompt = (
        f"QUESTION:\n{question}\n\n"
        f"REFERENCE ANSWER:\n{reference}\n\n"
        f"MODEL PREDICTION:\n{prediction}\n\n"
        f"Evaluate the prediction."
    )
    
    try:
        completion = client.chat.completions.create(
            # Using OpenRouter's free model identifier for Nemotron-3-Ultra
            model="nvidia/nemotron-3-ultra-550b-a55b:free",
            messages=[
                {"role": "system", "content": RUBRIC},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0, # Deterministic grading
        )
        
        response_text = completion.choices[0].message.content.strip()
        
        # Fallback parsing in case the model returns markdown JSON blocks
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
            
        result = json.loads(response_text)
        return result
    except Exception as e:
        logger.error(f"Failed to evaluate with Nemotron: {e}")
        return {"score": 0, "reasoning": f"API Error: {str(e)}"}

def process_benchmark(file_path: str, api_key: str):
    logger.info(f"Loading benchmark generations from {file_path}")
    try:
        with open(file_path, "r") as f:
            data = json.load(f)
    except Exception as e:
        logger.error(f"Failed to read input file: {e}")
        return

    # Expected format: list of dicts with 'question', 'reference', 'prediction'
    if not isinstance(data, list):
        logger.error("Input file must contain a JSON list of evaluation samples.")
        return

    total = len(data)
    correct = 0
    
    logger.info(f"Starting evaluation of {total} samples...")
    
    for i, item in enumerate(data):
        q = item.get("question", "")
        ref = item.get("reference", "")
        pred = item.get("prediction", "")
        
        result = evaluate_with_nemotron(q, ref, pred, api_key)
        
        if result.get("score") == 1:
            correct += 1
            
        # Log grades after every 10 samples
        if (i + 1) % 10 == 0:
            logger.info(f"Progress: {i + 1}/{total} | Current Accuracy: {(correct / (i + 1)) * 100:.2f}%")
            
    final_acc = (correct / total) * 100 if total > 0 else 0
    logger.info("=========================================")
    logger.info(f"FINAL SCORE FOR BENCHMARK: {os.path.basename(file_path)}")
    logger.info(f"Accuracy: {final_acc:.2f}% ({correct}/{total})")
    logger.info("=========================================")

def main():
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge using Nemotron Ultra (OpenRouter)")
    parser.add_argument("--input", type=str, help="Path to JSON file containing model generations")
    parser.add_argument("--mock", action="store_true", help="Run a quick mock test instead of reading a file")
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        logger.error("Please set the OPENROUTER_API_KEY environment variable.")
        return

    if args.mock:
        logger.info("Running mock evaluation...")
        mock_question = "What was NVIDIA's revenue in Q3 2023?"
        mock_reference = "NVIDIA's revenue in Q3 2023 was $18.12 billion."
        mock_prediction = "Based on the financial reports, the revenue for the third quarter of 2023 was $18.12B."
        
        logger.info("Sending to Nemotron Ultra...")
        result = evaluate_with_nemotron(mock_question, mock_reference, mock_prediction, api_key)
        
        logger.info(f"Result: {json.dumps(result, indent=2)}")
        if result.get("score") == 1:
            logger.info("✅ SUCCESS: Nemotron correctly identified the answer as accurate.")
        else:
            logger.warning("❌ FAIL: Nemotron graded the answer incorrectly.")
            
    elif args.input:
        process_benchmark(args.input, api_key)
    else:
        logger.error("Please provide an --input file or run with --mock")

if __name__ == "__main__":
    main()
