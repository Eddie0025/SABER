#!/usr/bin/env python3
"""
SABER KB Builder v3 — Curated, Short-Form Factual Knowledge Bases

Pulls datasets that contain SHORT factual statements (not paragraphs, not conversations).
Enforces a hard 200-character limit per fact to guarantee no paragraphs enter the KB.

Each KB is a SQLite database with:
- `knowledge` table: (id INTEGER, passage TEXT)
- `embeddings` table: (id INTEGER, embedding_blob BLOB)
"""

import os
import sys
import re
import sqlite3
import random
import logging
import numpy as np
from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("Factual_KB_Builder_v3")

OUTPUT_DIR = "data/offline_kb"
MAX_PASSAGES = 5000
MAX_FACT_CHARS = 200   # Hard ceiling — anything longer is discarded
MIN_FACT_CHARS = 15    # Too short to be useful for embedding

# ─── Dataset Sources Per Domain ────────────────────────────────────────
# Each entry: (hf_path, extractor_function_name, optional_kwargs)
# Extractors must return List[str] of short fact strings.

KB_SOURCES = {
    "science": [
        # SciQ: question + short answer only (NO support paragraphs)
        {"path": "allenai/sciq", "split": "train", "extractor": "extract_sciq"},
        # General true facts
        {"path": "ProCreations/simple-facts", "split": "train", "extractor": "extract_simple_facts"},
    ],
    "medical": [
        # MedMCQA: medical exam Q+A with short answers
        {"path": "openlifescienceai/medmcqa", "split": "train", "extractor": "extract_medmcqa"},
    ],
    "finance": [
        # Financial QA with short answers
        {"path": "virattt/financial-qa-10K", "split": "train", "extractor": "extract_financial_qa"},
        # FinanceBench: 500 precise numerical finance Q+A
        {"path": "virattt/financebench", "split": "train", "extractor": "extract_financebench"},
        # FinQA: 6k+ numerical reasoning Q+A from annual reports
        {"path": "ibm-research/finqa", "split": "train", "extractor": "extract_finqa", "trust_remote_code": True},
    ],
    "cybersecurity": [
        # InfoSec QA — we will extract ONLY the first sentence of each answer
        {"path": "pAILabs/infosec-security-qa", "split": "train", "extractor": "extract_infosec_first_sentence"},
        # CIRCL CVE-to-ATT&CK: 1k+ CVE entries with short titles, CWEs, CVSS
        {"path": "CIRCL/vulnerability-attack-techniques", "split": "train", "extractor": "extract_circl_cve"},
    ],
}


# ─── Extractors ────────────────────────────────────────────────────────

def extract_sciq(dataset) -> list:
    """SciQ: 'question' + 'correct_answer' only. NO 'support' field."""
    facts = []
    for row in dataset:
        q = row.get("question", "").strip()
        a = row.get("correct_answer", "").strip()
        if q and a:
            fact = f"{q} → {a}"
            facts.append(fact)
    return facts


def extract_simple_facts(dataset) -> list:
    """ProCreations/simple-facts: single 'fact' column."""
    facts = []
    for row in dataset:
        f = row.get("fact", "").strip()
        if f:
            facts.append(f)
    return facts


def extract_medmcqa(dataset) -> list:
    """MedMCQA: question + correct option answer."""
    facts = []
    for row in dataset:
        q = row.get("question", "").strip()
        cop = row.get("cop", 0)  # correct option index (1-based)
        options = [row.get("opa", ""), row.get("opb", ""), row.get("opc", ""), row.get("opd", "")]
        if 1 <= cop <= 4:
            correct = options[cop - 1].strip()
        else:
            continue
        if q and correct:
            fact = f"{q} → {correct}"
            facts.append(fact)
    return facts


def extract_financial_qa(dataset) -> list:
    """Financial QA: question + answer, take first sentence only."""
    facts = []
    for row in dataset:
        q = row.get("question", "").strip()
        a = row.get("answer", "").strip()
        if q and a:
            # Take only the first sentence of the answer
            first_sentence = re.split(r'(?<=[.!?])\s+', a)[0].strip()
            fact = f"{q} → {first_sentence}"
            facts.append(fact)
    return facts


def extract_infosec_first_sentence(dataset) -> list:
    """InfoSec QA: extract ONLY the first sentence of each answer (kill paragraphs)."""
    facts = []
    for row in dataset:
        q = row.get("question", "").strip()
        a = row.get("answer", "").strip()
        if q and a:
            first_sentence = re.split(r'(?<=[.!?])\s+', a)[0].strip()
            fact = f"{q} → {first_sentence}"
            facts.append(fact)
    return facts


def extract_financebench(dataset) -> list:
    """FinanceBench: question + short numerical answer."""
    facts = []
    for row in dataset:
        q = row.get("question", "").strip()
        a = row.get("answer", "").strip()
        if q and a:
            fact = f"{q} → {a}"
            facts.append(fact)
    return facts


def extract_finqa(dataset) -> list:
    """FinQA: financial numerical reasoning Q+A."""
    facts = []
    for row in dataset:
        q = row.get("question", "").strip()
        a = str(row.get("answer", "")).strip()
        if q and a and a != "":
            fact = f"{q} → {a}"
            facts.append(fact)
    return facts


def extract_circl_cve(dataset) -> list:
    """CIRCL CVE dataset: extract CVE ID + title + CWE as short factual entries."""
    facts = []
    for row in dataset:
        cve_id = str(row.get("id", "")).strip()
        title = str(row.get("title", "")).strip()
        
        # Handle list or string fields
        cwes_raw = row.get("cwes", "")
        if isinstance(cwes_raw, list):
            cwes = ", ".join(str(c) for c in cwes_raw)
        else:
            cwes = str(cwes_raw).strip()
        
        cvss = str(row.get("cvss_vector", "")).strip()
        
        techniques_raw = row.get("techniques", "")
        if isinstance(techniques_raw, list):
            techniques = ", ".join(str(t) for t in techniques_raw)
        else:
            techniques = str(techniques_raw).strip()
        
        if cve_id and title:
            fact = f"{cve_id}: {title}"
            facts.append(fact)
        
        if cve_id and cwes and cwes not in ("[]", "", "None"):
            fact = f"{cve_id} weakness: {cwes}"
            facts.append(fact)
        
        if cve_id and cvss:
            fact = f"{cve_id} CVSS: {cvss}"
            facts.append(fact)
        
        if cve_id and techniques and techniques not in ("[]", "", "None"):
            fact = f"{cve_id} ATT&CK: {techniques}"
            facts.append(fact)
    return facts


# ─── Core Builder ──────────────────────────────────────────────────────

EXTRACTORS = {
    "extract_sciq": extract_sciq,
    "extract_simple_facts": extract_simple_facts,
    "extract_medmcqa": extract_medmcqa,
    "extract_financial_qa": extract_financial_qa,
    "extract_infosec_first_sentence": extract_infosec_first_sentence,
    "extract_financebench": extract_financebench,
    "extract_finqa": extract_finqa,
    "extract_circl_cve": extract_circl_cve,
}


def apply_hard_filter(facts: list) -> list:
    """
    Hard length filter. Discards anything over MAX_FACT_CHARS or under MIN_FACT_CHARS.
    This mechanically guarantees no paragraphs enter the KB.
    """
    filtered = []
    discarded = 0
    for f in facts:
        if MIN_FACT_CHARS <= len(f) <= MAX_FACT_CHARS:
            filtered.append(f)
        else:
            discarded += 1
    logger.info(f"    Hard filter: kept {len(filtered)}, discarded {discarded} (>{MAX_FACT_CHARS} or <{MIN_FACT_CHARS} chars)")
    return filtered


def build_kb_for_domain(domain: str, embed_model):
    logger.info(f"{'='*60}")
    logger.info(f"Building KB for domain: {domain.upper()}")
    logger.info(f"{'='*60}")

    if domain not in KB_SOURCES:
        logger.error(f"Domain '{domain}' not configured in KB_SOURCES.")
        return

    all_facts = []
    for source in KB_SOURCES[domain]:
        path = source["path"]
        extractor_name = source["extractor"]
        extractor_fn = EXTRACTORS[extractor_name]

        try:
            logger.info(f"  Loading: {path}...")
            load_kwargs = {"split": source["split"]}
            if source.get("trust_remote_code"):
                load_kwargs["trust_remote_code"] = True
            ds = load_dataset(path, **load_kwargs)
            raw_facts = extractor_fn(ds)
            logger.info(f"    -> Extracted {len(raw_facts)} raw facts.")

            # Apply hard length filter
            clean_facts = apply_hard_filter(raw_facts)
            all_facts.extend(clean_facts)
        except Exception as e:
            logger.warning(f"    -> Failed to load {path}: {e}")

    if not all_facts:
        logger.error(f"  No valid facts found for {domain}!")
        return

    # Deduplicate
    unique_facts = list(set(all_facts))
    random.seed(42)
    if len(unique_facts) > MAX_PASSAGES:
        unique_facts = random.sample(unique_facts, MAX_PASSAGES)

    logger.info(f"  Final KB size: {len(unique_facts)} unique facts")

    # Log some samples for verification
    logger.info(f"  Sample facts:")
    for f in unique_facts[:5]:
        logger.info(f"    [{len(f)}c] {f}")

    # Embed
    logger.info(f"  Embedding {len(unique_facts)} facts...")
    batch_size = 64
    all_embeddings = []
    for i in range(0, len(unique_facts), batch_size):
        batch = unique_facts[i:i + batch_size]
        embs = embed_model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        all_embeddings.extend(embs)

    # Write to SQLite
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    db_path = os.path.join(OUTPUT_DIR, f"{domain}_kb_v2.db")

    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE knowledge (id INTEGER PRIMARY KEY, passage TEXT, hit_count INTEGER DEFAULT 0, last_accessed TEXT DEFAULT '')")
    cursor.execute("CREATE TABLE embeddings (id INTEGER PRIMARY KEY, embedding_blob BLOB)")

    for idx, (fact, emb) in enumerate(zip(unique_facts, all_embeddings)):
        cursor.execute("INSERT INTO knowledge (id, passage, hit_count, last_accessed) VALUES (?, ?, 0, '')", (idx, fact))
        emb_blob = np.array(emb, dtype=np.float32).tobytes()
        cursor.execute("INSERT INTO embeddings (id, embedding_blob) VALUES (?, ?)", (idx, emb_blob))

    conn.commit()
    conn.close()
    logger.info(f"  ✅ KB saved: {db_path} ({len(unique_facts)} facts)")


def main():
    logger.info("Loading BGE-base-en-v1.5 embedding model...")
    from sentence_transformers import SentenceTransformer
    local_path = "models/bge-base-en-v1.5"
    if os.path.exists(local_path):
        embed_model = SentenceTransformer(local_path)
    else:
        embed_model = SentenceTransformer("BAAI/bge-base-en-v1.5")

    domains = sys.argv[1:] if len(sys.argv) > 1 else list(KB_SOURCES.keys())
    for domain in domains:
        build_kb_for_domain(domain, embed_model)

    logger.info("\n✅ All KBs built successfully.")


if __name__ == "__main__":
    main()
