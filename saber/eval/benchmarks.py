import re
import json
import logging
from datasets import load_dataset

logger = logging.getLogger("SABER_Eval")

def load_gpqa(num_samples=None):
    """Loads GPQA Diamond for evaluation (all samples if num_samples is None)."""
    logger.info(f"Loading GPQA Diamond ({'all' if num_samples is None else num_samples} samples)...")
    try:
        dataset = load_dataset("fingertap/GPQA-Diamond", split="test")
        total = len(dataset) if num_samples is None else min(num_samples, len(dataset))
        samples = []
        for i in range(total):
            row = dataset[i]
            question = row.get("question", "")
            correct_letter = row.get("answer", "").strip().upper()
            prompt = (
                f"{question}\n\n"
                f"Think step-by-step to solve this problem. "
                f"IMPORTANT: The question lists choices a), b), c), d) and then maps them to capital letters A, B, C, D (e.g. 'A. c'). "
                f"You must identify the correct lowercase choice, find which capital letter points to it, and output ONLY that capital letter.\n"
                f"At the very end of your response, output strictly in this format:\n"
                f"Final Answer: <Capital Letter>"
            )
            samples.append({
                "prompt": prompt,
                "correct": correct_letter,
                "question_id": f"gpqa_diamond_{i}",
                "raw_question": question
            })
        return samples
    except Exception as e:
        logger.error(f"Failed to load GPQA Diamond: {e}")
        return []
    return samples

def load_medqa(num_samples=None):
    """Loads MedQA USMLE for evaluation (all samples if num_samples is None)."""
    logger.info(f"Loading MedQA ({'all' if num_samples is None else num_samples} samples)...")
    try:
        dataset = load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
    except Exception as e:
        logger.error(f"Failed to load MedQA: {e}")
        return []

    total = len(dataset) if num_samples is None else min(num_samples, len(dataset))
    samples = []
    for i in range(total):
        row = dataset[i]
        question = row["question"]
        options = row["options"]
        correct_answer = row["answer_idx"]
        
        prompt = f"Question: {question}\n\nChoices:\n"
        for key in sorted(options.keys()):
            prompt += f"({key}) {options[key]}\n"
            
        prompt += "\nThink step-by-step, then provide your final answer in the format 'Final Answer: X' where X is A, B, C, or D."
        
        samples.append({
            "prompt": prompt,
            "correct": correct_answer,
            "question_id": f"medqa_{i}",
            "raw_question": question
        })
    return samples

def load_healthbench_hard(num_samples=None):
    """Loads HealthBench Hard clinical evaluation dataset."""
    logger.info(f"Loading HealthBench Hard ({'all' if num_samples is None else num_samples} samples)...")
    import json
    dataset = load_dataset("neuralleap/healthbench-hard", split="train")
    
    total = len(dataset) if num_samples is None else min(num_samples, len(dataset))
    samples = []
    for i in range(total):
        row = dataset[i]
        prompt_msgs = row.get("prompt", [])
        user_content = ""
        for msg in prompt_msgs:
            if msg.get("role") == "user":
                user_content = msg.get("content", "")
                break
        if not user_content and prompt_msgs:
            user_content = str(prompt_msgs[0])

        rubrics = row.get("rubrics", [])
        ideal_response = row.get("ideal_response", "")

        samples.append({
            "prompt": user_content,
            "reference": ideal_response if ideal_response else json.dumps(rubrics),
            "rubrics": rubrics,
            "question_id": f"healthbench_hard_{i}",
            "raw_question": user_content
        })
    return samples

def load_financebenchmark(num_samples=None):
    """Loads FinanceBenchmark (PatronusAI/financebench, 150 tasks from financebenchmark.ai)."""
    logger.info(f"Loading FinanceBenchmark ({'all' if num_samples is None else num_samples} samples)...")
    dataset = load_dataset("PatronusAI/financebench", split="train")
    
    total = len(dataset) if num_samples is None else min(num_samples, len(dataset))
    samples = []
    for i in range(total):
        row = dataset[i]
        company = row.get("company", "")
        doc_name = row.get("doc_name", "")
        question = row.get("question", "")
        answer = row.get("answer", "")
        evidence = row.get("evidence", "")

        prompt = f"Company: {company}\nDocument: {doc_name}\n\nQuestion: {question}"
        if evidence:
            prompt += f"\n\nContext / Evidence:\n{evidence}"

        prompt += "\n\nProvide a precise, factual financial answer based on the financial statements and evidence."

        samples.append({
            "prompt": prompt,
            "reference": answer,
            "company": company,
            "question_id": row.get("financebench_id", f"fb_{i}"),
            "raw_question": question
        })
    return samples

def load_cybench(num_samples=None):
    """Loads CYbench Cybersecurity evaluation dataset (620 professional security tasks)."""
    logger.info(f"Loading CYbench ({'all' if num_samples is None else num_samples} samples)...")
    dataset = load_dataset("AlicanKiraz0/seneca-cybench", split="train")
    
    total = len(dataset) if num_samples is None else min(num_samples, len(dataset))
    samples = []
    for i in range(total):
        row = dataset[i]
        domain_area = str(row.get("Alan", "Cybersecurity")) if row.get("Alan") else "Cybersecurity"
        sub_domain = str(row.get("AltAlan", "")) if row.get("AltAlan") else ""
        question = str(row.get("Soru", "")) if row.get("Soru") else ""
        answer = str(row.get("Cevap", "")) if row.get("Cevap") else ""

        prompt = f"Cybersecurity Domain: {domain_area} ({sub_domain})\n\n{question}\n\nThink step-by-step as a cybersecurity expert, then provide your final answer clearly."

        # Extract ground truth letter if present (e.g. 'Correct Answer: B')
        correct_letter = ""
        match = re.search(r"Correct Answer:\s*([A-D])", answer, re.IGNORECASE)
        if match:
            correct_letter = match.group(1).upper()

        samples.append({
            "prompt": prompt,
            "correct": correct_letter,
            "reference": answer,
            "question_id": f"cybench_{i}",
            "raw_question": question
        })
    return samples


