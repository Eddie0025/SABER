import os
import json
import time
import requests
import re
from datasets import load_dataset
from saber.specialist import SpecialistEngine
from saber.orchestrator import Orchestrator
from saber.context import SessionContext

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
HF_TOKEN = os.environ.get("HF_TOKEN", "")
OUTPUT_FILE = "results/hle_hybrid_eval.jsonl"
MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"

os.makedirs("results", exist_ok=True)

def call_nemotron_judge(question, reference, student_answer):
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    }
    
    # We strictly instruct the model to output CORRECT or INCORRECT first.
    prompt = f"""You are an expert judge for Humanity's Last Exam (PhD-level questions).
Given the following question, the official reference answer, and the student's answer, determine if the student's answer is correct.

Question: {question}
Official Reference Answer: {reference}
Student Answer: {student_answer}

Reply with exactly one word: "CORRECT" or "INCORRECT". Then, briefly explain your reasoning on a new line."""
    
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}]
    }
    
    # Resilient backoff retry loop for OpenRouter rate limits
    for attempt in range(5):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            if resp.status_code == 429:
                print(f"   [API] Rate limited. Sleeping 15s... (Attempt {attempt+1}/5)")
                time.sleep(15)
                continue
            data = resp.json()
            if "choices" in data:
                return data["choices"][0]["message"]["content"]
            else:
                print(f"   [API] Error: {data}")
                time.sleep(15)
        except Exception as e:
            print(f"   [API] Request failed: {e}")
            time.sleep(15)
    return "INCORRECT (API Timeout/Failed)"

def evaluate_mcq(student_answer, reference):
    """Regex based local evaluator for Multiple Choice Questions"""
    ref_clean = str(reference).strip().upper()
    if len(ref_clean) > 1:
        # If the reference isn't a single letter, fallback to basic inclusion (imperfect, but fast)
        return ref_clean in student_answer.upper()
        
    last_letter_match = re.findall(r'\b([A-Z])\b', student_answer)
    if last_letter_match:
        if last_letter_match[-1] == ref_clean:
            return True
    return False

def run_benchmark():
    print("Loading Humanity's Last Exam (HLE)...")
    try:
        ds = load_dataset('cais/hle', split='test', token=HF_TOKEN)
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return
        
    print("Initializing SABER Engine...")
    engine = SpecialistEngine()
    engine.load_base_model()
    orchestrator = Orchestrator(engine)
    
    processed = 0
    batch_buffer = []
    
    print("\n==============================================")
    print("🚀 STARTING HLE HYBRID BENCHMARK RUN")
    print(f"API Judge: {MODEL}")
    print("==============================================")
    
    for i, q in enumerate(ds):
        question = q['question']
        reference = q.get('answer', '')
        
        # Hybrid Logic: Is it MCQ?
        is_mcq = False
        if 'Answer Choices:' in question or (isinstance(reference, str) and len(reference.strip()) == 1 and reference.strip().upper() in 'ABCDE'):
            is_mcq = True
            
        domain = orchestrator.get_routed_domain(question)
        print(f"\n[Q{i+1} | {domain.upper()} | MCQ={is_mcq}] Processing locally via SABER...")
        
        context = SessionContext()
        # Truncate question for log
        q_log = (question[:80] + '...') if len(question) > 80 else question
        print(f"Q: {q_log}")
        
        # Process the question through the native orchestrator with CoT thinking enabled
        thinking_trace, student_answer = orchestrator.process_with_thinking(question, context, sentinel_mode="1_sentinel")
        
        # We append the thinking trace for the OpenRouter judge to evaluate alongside the final answer
        full_student_answer = f"<think>{thinking_trace}</think>\n\nFinal Answer: {student_answer}"
        
        result = {
            "id": i+1,
            "question": question,
            "reference": reference,
            "student_answer": student_answer,
            "domain": domain,
            "is_mcq": is_mcq,
            "grade": None,
            "judge_feedback": None
        }
        
        if is_mcq:
            is_correct = evaluate_mcq(student_answer, reference)
            result["grade"] = "CORRECT" if is_correct else "INCORRECT"
            result["judge_feedback"] = "Local Regex Match"
            
            with open(OUTPUT_FILE, "a") as f:
                f.write(json.dumps(result) + "\n")
            print(f"-> [LOCAL GRADE]: {result['grade']}")
        else:
            batch_buffer.append(result)
            print(f"-> [BUFFERED] Added to API queue (Buffer size: {len(batch_buffer)}/10)")
            
            # Flush batch every 10 short-answer questions
            if len(batch_buffer) >= 10:
                print("\n==> [API] Firing batch of 10 to OpenRouter Nemotron-3-Ultra...")
                for item in batch_buffer:
                    feedback = call_nemotron_judge(item["question"], item["reference"], item["student_answer"])
                    item["judge_feedback"] = feedback
                    item["grade"] = "CORRECT" if "CORRECT" in feedback.upper()[:20] else "INCORRECT"
                    
                    with open(OUTPUT_FILE, "a") as f:
                        f.write(json.dumps(item) + "\n")
                    print(f"   - Q{item['id']} API Grade: {item['grade']}")
                batch_buffer.clear()
                
    # Flush remaining in buffer if benchmark ends early
    if batch_buffer:
        print(f"\n==> [API] Firing final batch of {len(batch_buffer)} to OpenRouter...")
        for item in batch_buffer:
            feedback = call_nemotron_judge(item["question"], item["reference"], item["student_answer"])
            item["judge_feedback"] = feedback
            item["grade"] = "CORRECT" if "CORRECT" in feedback.upper()[:20] else "INCORRECT"
            with open(OUTPUT_FILE, "a") as f:
                f.write(json.dumps(item) + "\n")
            print(f"   - Q{item['id']} API Grade: {item['grade']}")

    print("\n✅ Benchmark execution complete! Results saved to:", OUTPUT_FILE)
    engine.shutdown()

if __name__ == "__main__":
    run_benchmark()
