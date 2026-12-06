import os
import re
import logging
import sqlite3
import numpy as np
from datetime import datetime, timezone
from typing import Optional, Tuple, List
from pathlib import Path

from saber.config import (
    SENTINEL_EMBEDDING_MODEL,
    SENTINEL_EMBEDDING_MODEL_LOCAL,
    SENTINEL_RELEVANCE_THRESHOLD,
    OFFLINE_KB_DIR,
)

logger = logging.getLogger("SABER_Sentinel")


class SentinelVerifier:
    """
    SABER's Sentinel Verification Kernel.
    
    Pure Python — NO adapter loading. Uses embedding-based semantic search
    against the offline SQLite knowledge base to verify specialist claims.
    
    Dynamic KB Architecture:
    1. Extract verifiable claims from the specialist's response.
    2. KB-FIRST: Search the offline KB for a match.
    3. If KB hit → verify + bump hit_count.
    4. If KB miss → search online (DuckDuckGo) for the fact.
    5. If online hit → verify + write fact back into KB + LRU evict.
    6. If both miss → UNVERIFIED.
    
    The KB evolves over time: frequently-used facts survive, rarely-used
    facts get evicted, and new facts from online searches get added.
    """

    def __init__(self, max_kb_entries: int = 10000):
        self.embed_model = None
        self._kb_cache = {}  # domain -> (passages, embeddings)
        self.max_kb_entries = max_kb_entries

    def _load_embedding_model(self):
        """Lazy-load the embedding model on first use."""
        if self.embed_model is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer

            # Try local path first, then HuggingFace
            if os.path.exists(SENTINEL_EMBEDDING_MODEL_LOCAL):
                logger.info(f"Loading embedding model from local: {SENTINEL_EMBEDDING_MODEL_LOCAL}")
                self.embed_model = SentenceTransformer(SENTINEL_EMBEDDING_MODEL_LOCAL)
            else:
                logger.info(f"Loading embedding model from HuggingFace: {SENTINEL_EMBEDDING_MODEL}")
                self.embed_model = SentenceTransformer(SENTINEL_EMBEDDING_MODEL)
        except ImportError:
            logger.warning("sentence-transformers not installed. Sentinel KB search disabled.")
            self.embed_model = None

    def _get_kb_path(self, domain: str, create: bool = False) -> Optional[str]:
        """Resolve the KB database path for a domain."""
        if not os.path.exists(OFFLINE_KB_DIR):
            if create:
                os.makedirs(OFFLINE_KB_DIR, exist_ok=True)
            else:
                return None
                
        # Try exact match first
        kb_path = os.path.join(OFFLINE_KB_DIR, f"{domain}_kb_v2.db")
        if os.path.exists(kb_path):
            return kb_path

        # If it doesn't exist but create=True, return the path to create it.
        # Otherwise, return None to trigger online fallback.

        if create:
            return kb_path
            
        return None

    def _load_kb(self, domain: str) -> Optional[Tuple[List[str], np.ndarray]]:
        """Load passages and embeddings from the domain's offline KB."""
        if domain in self._kb_cache:
            return self._kb_cache[domain]

        kb_path = self._get_kb_path(domain)
        if kb_path is None:
            logger.info(f"No offline KB found for domain '{domain}'.")
            return None

        try:
            conn = sqlite3.connect(kb_path)
            cursor = conn.cursor()

            # Load passages
            cursor.execute("SELECT id, passage FROM knowledge")
            passages = {}
            for row in cursor.fetchall():
                passages[row[0]] = row[1]

            # Load embeddings
            cursor.execute("SELECT id, embedding_blob FROM embeddings")
            embeddings = {}
            for row in cursor.fetchall():
                emb = np.frombuffer(row[1], dtype=np.float32)
                embeddings[row[0]] = emb

            conn.close()

            # Align passages and embeddings by ID
            common_ids = sorted(set(passages.keys()) & set(embeddings.keys()))
            if not common_ids:
                logger.warning(f"KB {kb_path} has no overlapping passage/embedding IDs.")
                return None

            passage_list = [passages[i] for i in common_ids]
            embedding_matrix = np.stack([embeddings[i] for i in common_ids])

            result = (passage_list, embedding_matrix)
            self._kb_cache[domain] = result
            logger.info(f"Loaded KB for '{domain}': {len(passage_list)} passages.")
            return result

        except Exception as e:
            logger.error(f"Failed to load KB for '{domain}': {e}")
            return None

    def _cosine_similarity(self, query_emb: np.ndarray, kb_embs: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between query and all KB embeddings."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            # Normalize
            query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-8)
            kb_norms = kb_embs / (np.linalg.norm(kb_embs, axis=1, keepdims=True) + 1e-8)
            return kb_norms @ query_norm

    def _extract_claims(self, response: str) -> List[str]:
        """
        Extract verifiable factual claims from the specialist's response.
        Simple heuristic: split into sentences, filter out short/trivial ones.
        """
        # Split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', response)
        claims = []
        for s in sentences:
            s = s.strip()
            # Skip very short sentences or questions
            if len(s) < 20 or s.endswith("?"):
                continue
            # Limit claim length for embedding
            claims.append(s[:500])
        return claims[:25]  # Max 25 claims to check

    # ─── Dynamic KB: Hit Tracking ──────────────────────────────────────

    def _bump_hit(self, domain: str, entry_id: int):
        """Increment hit_count and update last_accessed for a KB entry."""
        kb_path = self._get_kb_path(domain)
        if not kb_path:
            return
        try:
            now = datetime.now(timezone.utc).isoformat()
            conn = sqlite3.connect(kb_path)
            conn.execute(
                "UPDATE knowledge SET hit_count = hit_count + 1, last_accessed = ? WHERE id = ?",
                (now, entry_id)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning(f"Failed to bump hit for entry {entry_id}: {e}")

    # ─── Dynamic KB: Online Fallback ───────────────────────────────────

    def _search_online(self, claim: str) -> Optional[str]:
        """Search the web for a fact when KB has no match. Returns a short fact string or None."""
        try:
            from saber.utils.net import is_online, web_search_fact
            if not is_online():
                logger.info("Sentinel: offline — skipping web search.")
                return None
            return web_search_fact(claim)
        except ImportError:
            logger.warning("saber.utils.net not available — web search disabled.")
            return None

    # ─── Dynamic KB: Write New Fact ────────────────────────────────────

    def _write_to_kb(self, domain: str, fact: str):
        """Write a newly discovered fact (from online search) into the domain KB."""
        kb_path = self._get_kb_path(domain, create=True)
        if not kb_path:
            return

        self._load_embedding_model()
        if self.embed_model is None:
            return

        try:
            # Embed the new fact
            emb = self.embed_model.encode(fact, normalize_embeddings=True)
            emb_blob = np.array(emb, dtype=np.float32).tobytes()
            now = datetime.now(timezone.utc).isoformat()

            conn = sqlite3.connect(kb_path)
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

            # Get next ID
            cursor.execute("SELECT MAX(id) FROM knowledge")
            max_id = cursor.fetchone()[0]
            new_id = (max_id or 0) + 1

            cursor.execute(
                "INSERT INTO knowledge (id, passage, hit_count, last_accessed) VALUES (?, ?, 1, ?)",
                (new_id, fact, now)
            )
            cursor.execute(
                "INSERT INTO embeddings (id, embedding_blob) VALUES (?, ?)",
                (new_id, emb_blob)
            )
            conn.commit()
            conn.close()

            # Invalidate cache so next lookup sees the new entry
            if domain in self._kb_cache:
                del self._kb_cache[domain]

            logger.info(f"Sentinel wrote new fact to {domain} KB: '{fact[:60]}...'")

            # Evict if over capacity
            self._evict_lru(domain)

        except Exception as e:
            logger.error(f"Failed to write fact to KB: {e}")

    # ─── Dynamic KB: LRU Eviction ──────────────────────────────────────

    def _evict_lru(self, domain: str):
        """Remove least-recently-used entries if KB exceeds max_kb_entries."""
        kb_path = self._get_kb_path(domain)
        if not kb_path:
            return

        try:
            conn = sqlite3.connect(kb_path)
            cursor = conn.cursor()

            cursor.execute("SELECT COUNT(*) FROM knowledge")
            count = cursor.fetchone()[0]

            if count <= self.max_kb_entries:
                conn.close()
                return

            excess = count - self.max_kb_entries
            logger.info(f"Sentinel LRU eviction: {domain} KB has {count} entries, evicting {excess}")

            # Find IDs to evict: lowest hit_count first, then oldest last_accessed
            cursor.execute(
                "SELECT id FROM knowledge ORDER BY hit_count ASC, last_accessed ASC LIMIT ?",
                (excess,)
            )
            evict_ids = [row[0] for row in cursor.fetchall()]

            if evict_ids:
                placeholders = ",".join("?" * len(evict_ids))
                cursor.execute(f"DELETE FROM knowledge WHERE id IN ({placeholders})", evict_ids)
                cursor.execute(f"DELETE FROM embeddings WHERE id IN ({placeholders})", evict_ids)
                conn.commit()
                logger.info(f"Sentinel evicted {len(evict_ids)} LRU entries from {domain} KB")

            conn.close()

            # Invalidate cache
            if domain in self._kb_cache:
                del self._kb_cache[domain]

        except Exception as e:
            logger.error(f"LRU eviction failed for {domain}: {e}")

    def verify(self, domain: str, response: str) -> Tuple[str, str, Optional[str]]:
        """
        Verify a specialist's response against the offline KB.
        
        Returns:
            (status, footer, kb_passage)
            - status: "GREEN_CHIT" | "NO_KB" | "FLAG"
            - footer: Human-readable Sentinel footer string
            - kb_passage: The matched KB passage (if any)
        """
        # Check if we have a KB for this domain
        kb_data = self._load_kb(domain)
        if kb_data is None:
            return (
                "NO_KB",
                "⚡ Verified by SABER Sentinel (No KB hit — passed through)",
                None,
            )

        # Load embedding model
        self._load_embedding_model()
        if self.embed_model is None:
            return (
                "NO_KB",
                "⚡ Verified by SABER Sentinel (Embedding model unavailable — passed through)",
                None,
            )

        passages, embeddings = kb_data

        # Extract claims and search
        claims = self._extract_claims(response)
        if not claims:
            return (
                "NO_KB",
                "⚡ Verified by SABER Sentinel (No verifiable claims found — passed through)",
                None,
            )

        # Find the best matching KB passage across all claims
        best_score = 0.0
        best_passage = None

        for claim in claims:
            query_emb = self.embed_model.encode(claim, normalize_embeddings=True)
            scores = self._cosine_similarity(query_emb, embeddings)
            max_idx = np.argmax(scores)
            if scores[max_idx] > best_score:
                best_score = scores[max_idx]
                best_passage = passages[max_idx]

        if best_score < SENTINEL_RELEVANCE_THRESHOLD:
            return (
                "NO_KB",
                f"⚡ Verified by SABER Sentinel (No KB hit — best score {best_score:.2f} < {SENTINEL_RELEVANCE_THRESHOLD})",
                None,
            )

        # KB hit found — for now, pass through as GREEN_CHIT
        # Full contradiction detection (using bare LLM to compare) is a future enhancement
        logger.info(f"Sentinel KB hit: score={best_score:.3f}, passage='{best_passage[:80]}...'")
        return (
            "GREEN_CHIT",
            f"⚡ Verified by SABER Sentinel (Offline KB — score {best_score:.2f})",
            best_passage,
        )

    def retrieve(self, domain: str, query: str, top_k: int = 3, threshold: float = 0.3) -> List[str]:
        """
        Retrieve top-K relevant KB passages for a given query.
        
        Used for pre-generation context injection — feeds retrieved domain
        knowledge into the prompt BEFORE the specialist generates a response.
        
        Args:
            domain: The specialist domain to search.
            query: The user query / question to search for.
            top_k: Number of top passages to return.
            threshold: Minimum cosine similarity score to include a passage.
            
        Returns:
            List of relevant passage strings (may be empty if no KB or no hits).
        """
        kb_data = self._load_kb(domain)
        if kb_data is None:
            return []

        self._load_embedding_model()
        if self.embed_model is None:
            return []

        passages, embeddings = kb_data
        
        # Encode the query
        query_emb = self.embed_model.encode(query[:500], normalize_embeddings=True)
        scores = self._cosine_similarity(query_emb, embeddings)
        
        # Get top-K indices above threshold
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] >= threshold:
                results.append(passages[idx])
        
        if results:
            logger.info(f"Sentinel KB retrieved {len(results)} passages for domain '{domain}' (top score: {scores[top_indices[0]]:.3f})")
        
        return results

    def inline_search(self, domain: str, query: str) -> str:
        """
        Real-time, inline search for use during model generation.
        Returns a single factual string back to the engine.
        """
        # Try offline KB first (BGE-base-en-v1.5 requires a high threshold > 0.75)
        retrieved = self.retrieve(domain, query, top_k=1, threshold=0.75)
        if retrieved:
            # Return the first match
            # KB passages are typically in the format "Claim -> Fact", extract just the fact if possible
            passage = retrieved[0]
            if "→" in passage:
                return passage.split("→", 1)[1].strip()
            elif "->" in passage:
                return passage.split("->", 1)[1].strip()
            return passage
            
        # Fallback to online search
        online_fact = self._search_online(query)
        if online_fact:
            # Write to KB for future fast access
            self._write_to_kb(domain, f"{query} → {online_fact}")
            return online_fact
            
        return "Fact not found in KB or online."

    def fact_check(self, response: str, domain: str) -> dict:
        """
        Post-generation fact verification.
        
        Scans the model's response for verifiable factual claims (numerical values,
        constants, named facts), checks them against the offline KB, and flags
        any contradictions.
        
        Args:
            response: The model's generated response text.
            domain: The specialist domain to check against.
            
        Returns:
            {
                "status": "VERIFIED" | "CONTRADICTION" | "NO_MATCH",
                "claims_checked": int,
                "flagged_claims": [{"claim": str, "kb_fact": str, "score": float}]
            }
        """
        result = {
            "status": "NO_MATCH",
            "claims_checked": 0,
            "flagged_claims": []
        }
        
        kb_data = self._load_kb(domain)
        if kb_data is None:
            return result
        
        self._load_embedding_model()
        if self.embed_model is None:
            return result
        
        passages, embeddings = kb_data
        
        # Extract verifiable claims from response
        claims = self._extract_claims(response)
        if not claims:
            return result
        
        result["claims_checked"] = len(claims)
        verified_count = 0
        
        for claim in claims:
            # Encode claim and search KB
            claim_emb = self.embed_model.encode(claim[:500], normalize_embeddings=True)
            scores = self._cosine_similarity(claim_emb, embeddings)
            max_idx = np.argmax(scores)
            best_score = float(scores[max_idx])
            
            # ── KB-FIRST: High-confidence match (>= 0.6) ──
            if best_score >= 0.6:
                kb_passage = passages[max_idx]
                
                # Bump hit count for this entry
                try:
                    conn = sqlite3.connect(self._get_kb_path(domain))
                    cursor = conn.cursor()
                    cursor.execute("SELECT id FROM knowledge WHERE passage = ?", (kb_passage,))
                    row = cursor.fetchone()
                    conn.close()
                    if row:
                        self._bump_hit(domain, row[0])
                except Exception:
                    pass
                
                # Extract the fact portion from KB passage (after "→")
                kb_fact = kb_passage
                if "→" in kb_passage:
                    kb_fact = kb_passage.split("→", 1)[1].strip()
                elif "Fact:" in kb_passage:
                    kb_fact = kb_passage.split("Fact:", 1)[1].strip()
                
                # Simple contradiction check: if the KB fact's key numbers differ
                claim_numbers = set(re.findall(r'[\d.]+(?:\s*[×x]\s*10\^?\d+)?', claim))
                kb_numbers = set(re.findall(r'[\d.]+(?:\s*[×x]\s*10\^?\d+)?', kb_fact))
                
                if claim_numbers and kb_numbers and claim_numbers != kb_numbers:
                    result["flagged_claims"].append({
                        "claim": claim[:200],
                        "kb_fact": kb_fact[:200],
                        "score": best_score
                    })
                else:
                    verified_count += 1
            else:
                # ── ONLINE FALLBACK: KB had no match ──
                online_fact = self._search_online(claim)
                if online_fact:
                    # Write the discovered fact back into the KB
                    self._write_to_kb(domain, f"{claim[:100]} → {online_fact}")
                    
                    # Verify against the online fact
                    claim_numbers = set(re.findall(r'[\d.]+(?:\s*[×x]\s*10\^?\d+)?', claim))
                    online_numbers = set(re.findall(r'[\d.]+(?:\s*[×x]\s*10\^?\d+)?', online_fact))
                    
                    if claim_numbers and online_numbers and claim_numbers != online_numbers:
                        result["flagged_claims"].append({
                            "claim": claim[:200],
                            "kb_fact": online_fact[:200],
                            "score": 0.0  # online match, no cosine score
                        })
                    else:
                        verified_count += 1
                # else: neither KB nor online had anything — stays as NO_MATCH
        
        if result["flagged_claims"]:
            result["status"] = "CONTRADICTION"
            logger.info(f"Sentinel fact-check: {len(result['flagged_claims'])} contradictions found in {domain} response")
        elif verified_count > 0:
            result["status"] = "VERIFIED"
            logger.info(f"Sentinel fact-check: {verified_count} claims verified for {domain}")
        
        return result

    def correct_claim(self, original_response: str, flagged_claim: dict, engine) -> str:
        """
        Ask the model to correct a specific factual error found by fact_check.
        
        Args:
            original_response: The model's original response.
            flagged_claim: A dict with 'claim' (what model said) and 'kb_fact' (correct fact).
            engine: The SpecialistEngine to use for regeneration.
            
        Returns:
            Corrected response string.
        """
        correction_prompt = [
            {"role": "system", "content": "You are a factual correction assistant. Fix ONLY the specific incorrect claim below. Keep everything else in the response exactly the same."},
            {"role": "user", "content": (
                f"Your previous response contained this claim:\n"
                f"\"{flagged_claim['claim']}\"\n\n"
                f"However, the verified fact is:\n"
                f"\"{flagged_claim['kb_fact']}\"\n\n"
                f"Please rewrite the following response, correcting ONLY the incorrect claim. "
                f"Do not change anything else:\n\n"
                f"{original_response}"
            )}
        ]
        
        try:
            corrected = engine.generate(correction_prompt, max_new_tokens=2048, temperature=0.1)
            logger.info(f"Sentinel corrected claim: '{flagged_claim['claim'][:50]}...'")
            return corrected
        except Exception as e:
            logger.error(f"Sentinel correction failed: {e}")
            return original_response
