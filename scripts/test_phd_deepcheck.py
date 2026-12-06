import os
import sys
import logging

logging.basicConfig(level=logging.ERROR)

from saber.specialist import SpecialistEngine
from saber.orchestrator import Orchestrator
from saber.context import SessionContext
from saber.eval.benchmarks import load_gpqa, load_medqa

def run():
    print("Pulling PhD++ Evaluation Sets...")
    # Load 2 hard GPQA Diamond questions
    gpqa = load_gpqa(2)
    # Load 2 hard MedQA questions
    medqa = load_medqa(2)
    
    print("Warming up SABER Engine and Orchestrator...")
    engine = SpecialistEngine()
    engine.load_base_model()
    orchestrator = Orchestrator(engine)
    
    print("\n==============================================")
    print("🧪 DOMAIN: SCIENCE (Biology, Chemistry, Maths)")
    print("==============================================")
    for i, q in enumerate(gpqa):
        print(f"\n[Question {i+1}] {q['raw_question'][:200]}...")
        context = SessionContext()
        ans = orchestrator.process(q['prompt'], context)
        print(f"\n>> SABER Output:\n{ans}")
        print(f"   (Correct Answer: {q['correct']})")
        print("-" * 50)
        
    print("\n==============================================")
    print("🩺 DOMAIN: MEDICAL (USMLE)")
    print("==============================================")
    for i, q in enumerate(medqa):
        print(f"\n[Question {i+1}] {q['prompt'][:200]}...")
        context = SessionContext()
        ans = orchestrator.process(q['prompt'], context)
        print(f"\n>> SABER Output:\n{ans}")
        print(f"   (Correct Answer Index: {q.get('correct', 'N/A')})")
        print("-" * 50)
        
    print("\n==============================================")
    print("🧬 DOMAIN: CROSS-DOMAIN (Biology + Medical)")
    print("==============================================")
    
    cross_q = (
        "A patient with a confirmed KRAS G12C mutation presents with acute respiratory failure. "
        "Explain the exact molecular chemistry of this mutation's effect on GTPase activity and "
        "how the subsequent hyperactive signaling pathway biologically triggers ARDS at the cellular level."
    )
    
    print(f"\n[Cross-Domain Scenario] {cross_q}")
    context = SessionContext()
    ans = orchestrator.process(cross_q, context)
    print(f"\n>> SABER Output:\n{ans}")
    print("=" * 50)
    
    engine.shutdown()

if __name__ == '__main__':
    run()
