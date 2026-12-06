import sys
from saber.specialist import SpecialistEngine
from mlx_lm import generate

def run_bare():
    print("Loading engine...", flush=True)
    engine = SpecialistEngine(use_4bit=True)
    engine.load_base_model()

    prompt = "Derive the time dilation formula from the postulates of special relativity using the light clock thought experiment."

    print("\n============================================================")
    print("🤖 BARE QWEN (No Tools, No Fact-Check)")
    print("============================================================")
    messages = [{"role": "user", "content": prompt}]
    prompt_text = engine.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    print("--- GENERATION START ---", flush=True)
    # Using verbose=True will stream the tokens to stdout as they are generated
    qwen_out = generate(engine.model, engine.tokenizer, prompt=prompt_text, max_tokens=4000, verbose=True)
    print("\n--- GENERATION END ---", flush=True)

if __name__ == "__main__":
    run_bare()
