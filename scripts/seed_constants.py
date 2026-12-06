#!/usr/bin/env python3
import os
import sqlite3
import numpy as np
import logging
from datetime import datetime, timezone
from sentence_transformers import SentenceTransformer

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("SeedConstants")

# Paths
KB_PATH = "data/offline_kb/science_kb_v2.db"
MODEL_NAME = "BAAI/bge-base-en-v1.5"
LOCAL_MODEL_PATH = "models/bge-base-en-v1.5"

CONSTANTS = [
    "The exact value of the speed of light in vacuum (c) is 299792458 m/s.",
    "The exact value of the gravitational constant (G) is 6.6743e-11 m^3/(kg·s^2).",
    "The exact value of the Planck constant (h) is 6.62607015e-34 J·s.",
    "The exact value of the reduced Planck constant (hbar) is 1.054571817e-34 J·s.",
    "The exact value of the elementary charge (e) is 1.602176634e-19 C.",
    "The exact value of the vacuum permittivity (epsilon_0) is 8.8541878128e-12 F/m.",
    "The exact value of the vacuum permeability (mu_0) is 1.25663706212e-6 N/A^2.",
    "The exact value of the electron mass (m_e) is 9.1093837015e-31 kg.",
    "The exact value of the proton mass (m_p) is 1.67262192369e-27 kg.",
    "The exact value of the neutron mass (m_n) is 1.67492749804e-27 kg.",
    "The exact value of the Boltzmann constant (k_B) is 1.380649e-23 J/K.",
    "The exact mass of the Sun (M_sun) is 1.98847e30 kg.",
    "The exact radius of the Sun (R_sun) is 6.957e8 m.",
    "The exact mass of the Earth (M_earth) is 5.9722e24 kg.",
    "The exact radius of the Earth (R_earth) is 6.371e6 m.",
    "The exact mass of Jupiter (M_jupiter) is 1.89813e27 kg.",
    "The exact value of the Bohr radius (a_0) is 5.29177210903e-11 m.",
    "For a polytropic index n=3, the Lane-Emden constant omega_3^0 is approximately 2.018236.",
    "The Chandrasekhar mass limit formula is exactly M_ch = (omega_3^0) * (sqrt(3*pi)/2) * (hbar * c / G)^(3/2) * (1 / (mu_e * m_H)^2).",
    "The standard Chandrasekhar limit is approximately 1.44 solar masses.",
    "The exact numerical value of the fine-structure constant (alpha) is 0.0072973525693.",
    "The exact numerical value of the Rydberg constant (R_infinity) is 10973731.568160 m^-1.",
    "The Hawking radiation temperature formula is exactly T_H = (hbar * c^3) / (8 * pi * G * M * k_B)."
]

def main():
    if not os.path.exists("data/offline_kb"):
        os.makedirs("data/offline_kb", exist_ok=True)
        
    logger.info("Loading embedding model...")
    if os.path.exists(LOCAL_MODEL_PATH):
        model = SentenceTransformer(LOCAL_MODEL_PATH)
    else:
        model = SentenceTransformer(MODEL_NAME)
        
    logger.info(f"Connecting to KB at {KB_PATH}...")
    conn = sqlite3.connect(KB_PATH)
    cursor = conn.cursor()
    
    # Initialize tables if they don't exist
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS knowledge (
            id INTEGER PRIMARY KEY,
            passage TEXT,
            hit_count INTEGER DEFAULT 0,
            last_accessed TEXT
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS embeddings (
            id INTEGER PRIMARY KEY,
            embedding_blob BLOB,
            FOREIGN KEY(id) REFERENCES knowledge(id) ON DELETE CASCADE
        )
    ''')
    
    cursor.execute("SELECT MAX(id) FROM knowledge")
    max_id = cursor.fetchone()[0]
    next_id = (max_id or 0) + 1
    
    logger.info(f"Seeding {len(CONSTANTS)} constants...")
    
    embs = model.encode(CONSTANTS, normalize_embeddings=True, show_progress_bar=False)
    
    now = datetime.now(timezone.utc).isoformat()
    
    for i, (fact, emb) in enumerate(zip(CONSTANTS, embs)):
        current_id = next_id + i
        cursor.execute(
            "INSERT INTO knowledge (id, passage, hit_count, last_accessed) VALUES (?, ?, 1, ?)",
            (current_id, fact, now)
        )
        emb_blob = np.array(emb, dtype=np.float32).tobytes()
        cursor.execute(
            "INSERT INTO embeddings (id, embedding_blob) VALUES (?, ?)",
            (current_id, emb_blob)
        )
        
    conn.commit()
    conn.close()
    
    logger.info("Successfully seeded KB with physical constants!")

if __name__ == "__main__":
    main()
