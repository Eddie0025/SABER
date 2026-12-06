import sys
import time
from saber.specialist import SpecialistEngine

def run_saber():
    print("Loading engine...", flush=True)
    engine = SpecialistEngine(use_4bit=True)
    engine.load_base_model()

    prompt = "Derive the time dilation formula from the postulates of special relativity using the light clock thought experiment."

    print("\n============================================================")
    print("⚔️ SABER (AST Calculator + Native Loop Breaker)")
    print("============================================================")
    
    # We provide the standard physics specialist system prompt
    messages = [
        {"role": "system", "content": "You are an elite PhD-level physics specialist. Provide rigorous, clear derivations. Use the calculator <<CALC: expr>> for complex arithmetic."},
        {"role": "user", "content": prompt}
    ]
    
    print("--- GENERATION START ---", flush=True)
    t0 = time.time()
    # Using the SpecialistEngine's custom generator
    saber_out = engine.generate(messages, max_new_tokens=4000, thinking_mode=True)
    t1 = time.time()
    
    print("\n" + saber_out)
    print(f"\n--- GENERATION END ({t1-t0:.2f} seconds) ---", flush=True)

if __name__ == "__main__":
    run_saber()
