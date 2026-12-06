import os
import sys
import logging

logging.basicConfig(level=logging.ERROR)

from datasets import load_dataset
from saber.specialist import SpecialistEngine
from saber.orchestrator import Orchestrator
from saber.context import SessionContext

def run():
    print("Pulling Humanity's Last Exam (HLE)...")
    
    token1 = os.environ.get("HF_TOKEN", "")
    token2 = os.environ.get("HF_TOKEN_FALLBACK", "")
    
    ds = None
    try:
        ds = load_dataset('cais/hle', split='test', token=token1)
    except Exception as e:
        print(f"Failed with token1. Trying token2...")
        try:
            ds = load_dataset('cais/hle', split='test', token=token2)
        except Exception as e2:
            print(f"Could not authenticate to pull HLE: {e2}")
            return
            
    print(f"Successfully loaded {len(ds)} questions from Humanity's Last Exam!")
    
    # We'll run a quick gauntlet of the first 2 questions to prove the benchmark pipeline works
    ds_subset = ds.select(range(2))
    
    print("Warming up SABER Engine and Orchestrator...")
    engine = SpecialistEngine()
    engine.load_base_model()
    orchestrator = Orchestrator(engine)
    
    print("\n==============================================")
    print("🏛️ BENCHMARK: HUMANITY'S LAST EXAM (HLE)")
    print("==============================================")
    for i, q in enumerate(ds_subset):
        question = q['question']
        print(f"\n[HLE Question {i+1}] {question[:200]}...")
        context = SessionContext()
        ans = orchestrator.process(question, context)
        print(f"\n>> SABER Output:\n{ans}")
        print(f"   (Correct Answer: {q.get('answer', 'N/A')})")
        print("-" * 50)
        
    engine.shutdown()

if __name__ == '__main__':
    run()
