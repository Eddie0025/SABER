import time
from saber.specialist import SpecialistEngine
from saber.sentinel import SentinelVerifier
from mlx_lm import generate

def compare():
    print("Loading engine...")
    engine = SpecialistEngine(use_4bit=True)
    engine.load_base_model()
    
    print("Loading Sentinel...")
    sentinel = SentinelVerifier()
    
    prompt = "Calculate the precise orbital period of a satellite in a circular orbit 400 km above the Earth's surface. Assume Earth mass = 5.972e24 kg, Earth radius = 6371 km, G = 6.67430e-11. Give the final answer in exact seconds, and then in minutes."

    print("\n============================================================")
    print("🤖 BARE QWEN (No Tools, No Fact-Check)")
    print("============================================================")
    messages_bare = [{"role": "user", "content": prompt}]
    prompt_text = engine.tokenizer.apply_chat_template(messages_bare, tokenize=False, add_generation_prompt=True)
    
    t0 = time.time()
    qwen_out = generate(engine.model, engine.tokenizer, prompt=prompt_text, max_tokens=4000, verbose=False)
    t1 = time.time()
    
    print(qwen_out)
    print(f"\n=> Bare Qwen Time: {t1-t0:.2f}s | Length: {len(qwen_out)} chars")

    print("\n============================================================")
    print("⚔️ SABER (AST Calculator + Sentinel)")
    print("============================================================")
    messages_saber = [
        {"role": "system", "content": "You are a PhD-level physics specialist. You MUST use the calculator tool for any arithmetic. Use the format <<CALC: expr>>."},
        {"role": "user", "content": prompt}
    ]
    
    t0 = time.time()
    saber_raw = engine.generate(messages_saber, max_new_tokens=4000, thinking_mode=True)
    
    print("\n[Sentinel Fact-Check Running...]")
    fact_res = sentinel.fact_check(saber_raw, "science")
    if fact_res["status"] == "CONTRADICTION":
        print("[Sentinel] Contradiction found! Auto-correcting...")
        saber_final = sentinel.correct_claim(saber_raw, fact_res["flagged_claims"][0], engine)
    else:
        saber_final = saber_raw
    t1 = time.time()

    print("\n" + saber_final)
    print(f"\n=> SABER Time: {t1-t0:.2f}s | Length: {len(saber_final)} chars | FC Status: {fact_res['status']}")

if __name__ == "__main__":
    compare()
