import re
import uuid
import logging
from typing import Optional, Tuple

from saber.config import (
    CASUAL_PATTERNS, ALL_DOMAINS, SPECIALIST_DOMAINS,
    DOMAIN_SYSTEM_PROMPTS, DEFAULT_MAX_NEW_TOKENS, DEFAULT_THINKING_MAX_TOKENS,
    LONG_FORM_SPECIALISTS
)
from saber.specialist import SpecialistEngine
from saber.context import SessionContext
from saber.cot_maintainer import CoTMaintainer
from saber.signal import QUERY_SIGNAL, TASK_SIGNAL, OUTPUT_SIGNAL
from saber.audit import audit_ledger

logger = logging.getLogger("SABER_Orchestrator")

# Coding sub-domains that should route to the Coding Sector
CODING_ROUTE_DOMAINS = {"python", "javascript", "sql", "coding"}


class Orchestrator:
    """
    SABER's main entry point. Implements the 2-tiered intent gate from architecture.md:
    
    Tier 1: Fast pattern match against known casual phrases (<1ms).
    Tier 2: LLM semantic intent classification using the bare base model.
    
    Routes domain queries to the appropriate specialist adapter, invokes the
    Sentinel for verification, and returns the final response with a footer.
    """

    def __init__(self, engine: SpecialistEngine, sentinel=None):
        self.engine = engine
        self.cot = CoTMaintainer()
        self.sentinel = sentinel

    # ─── Tier 1: Fast Pattern Match ───────────────────────────────────

    def _is_casual_tier1(self, query: str) -> bool:
        """
        Tier 1 gate: normalized string match against known casual patterns.
        Runs in <1ms. Catches greetings, thanks, goodbyes.
        """
        normalized = re.sub(r"[^a-z0-9\s]", "", query.lower()).strip()
        return normalized in CASUAL_PATTERNS

    # ─── Tier 2: LLM Intent Classification ────────────────────────────

    def _classify_intent(self, query: str) -> str:
        """
        Tier 2 gate: use the orchestrator adapter (or bare model fallback) to classify the query into a domain.
        Returns one of the domain labels or 'casual_chat'.
        """
        from saber.config import BASE_DOMAIN_SYSTEM_PROMPTS
        
        domain_descriptions = []
        for d in ALL_DOMAINS:
            if d in BASE_DOMAIN_SYSTEM_PROMPTS:
                # Shorten description for context window efficiency
                desc = BASE_DOMAIN_SYSTEM_PROMPTS[d].split(".")[0].strip()
                domain_descriptions.append(f"- {d}: {desc}")
            else:
                domain_descriptions.append(f"- {d}")
        
        domain_list_str = "\n".join(domain_descriptions) + "\n- casual_chat: Greetings, small talk, or non-technical chitchat"
        
        classification_prompt = [
            {
                "role": "system",
                "content": (
                    "You are the SABER Intent Router. Your ONLY job is to classify the user's query into exactly ONE of the following domains:\n"
                    f"{domain_list_str}\n\n"
                    "CRITICAL RULES:\n"
                    "- If the query is about chess, puzzles, or formal logic, route to 'reasoning'.\n"
                    "- If the query is about philosophy, social theorems, or ethics, route to 'humanities'.\n"
                    "- Respond with ONLY the domain name in lowercase. No other text."
                ),
            },
            {"role": "user", "content": query},
        ]

        # Generate domain classification using the base model (silent)
        raw = self.engine.generate_bare(
            classification_prompt, max_new_tokens=10, temperature=0.0, quiet=True
        )

        # Parse the response — find the first valid domain label
        raw_lower = raw.strip().lower().replace("-", "_")
        if "casual_chat" in raw_lower or raw_lower == "casual":
            return "casual_chat"
        for domain in ALL_DOMAINS:
            if domain in raw_lower:
                return domain

        # If no match, default to reasoning
        logger.warning(f"Could not parse domain from classifier output: '{raw}'. Defaulting to reasoning.")
        return "reasoning"

    # ─── Main Processing Pipeline ─────────────────────────────────────

    def _get_sentinel(self):
        """Lazy-load SentinelVerifier when needed."""
        if self.sentinel is None:
            if getattr(self.engine, "sentinel", None) is not None:
                self.sentinel = self.engine.sentinel
            else:
                from saber.sentinel import SentinelVerifier
                self.sentinel = SentinelVerifier()
                self.engine.sentinel = self.sentinel
        return self.sentinel

    @staticmethod
    def _split_thinking(raw_response: str) -> Tuple[str, str]:
        """Extract thinking trace and clean answer, handling prompt-opened <think>."""
        if "</think>" in raw_response:
            before, after = raw_response.split("</think>", 1)
            return before.replace("<think>", "").strip(), after.strip()
        if "<think>" in raw_response:
            return raw_response.replace("<think>", "").strip(), ""
        return "", raw_response.strip()

    def process(self, query: str, context: SessionContext) -> str:
        """
        End-to-end query processing.
        
        1. Log the incoming query
        2. Run Tier 1 casual check & Tier 2 LLM classification
        3. Route to the appropriate specialist or respond with bare model
        4. Return the final response with Sentinel footer
        """
        query_id = f"q_{uuid.uuid4().hex[:8]}"

        # Add user message to session context
        context.add_message("user", query)

        # ── Tier 1: Fast casual check ──
        if self._is_casual_tier1(query):
            domain = "casual_chat"
        else:
            # ── Tier 2: LLM Intent Classification ──
            domain = self._classify_intent(query)

        logger.info(f"[{query_id}] Classified domain: {domain}")

        query_signal = QUERY_SIGNAL(
            signal_id=query_id,
            user_input=query,
            is_casual_chat=(domain == "casual_chat"),
        )
        query_signal.freeze_and_hash()
        audit_ledger.log_signal(query_signal)

        if domain == "casual_chat":
            logger.info(f"[{query_id}] CASUAL — responding with bare model.")
            response = self.engine.generate_bare(context.get_history(), max_new_tokens=256)
            context.add_message("assistant", response)
            return response

        # ── Domain Routing ──
        self.engine.set_domain(domain)

        task_signal = TASK_SIGNAL(
            signal_id=f"t_{uuid.uuid4().hex[:8]}",
            query_id=query_id,
            domain=domain,
            requires_coding=(domain in CODING_ROUTE_DOMAINS),
            context=query,
        )
        task_signal.freeze_and_hash()
        audit_ledger.log_signal(task_signal)

        if domain == "coding":
            response = self._execute_specialist("python", context, query_id)
        else:
            response = self._execute_specialist(domain, context, query_id)

        context.add_message("assistant", response)
        context.set_metadata("last_domain", domain)
        return response

    def process_with_thinking(self, query: str, context: SessionContext, sentinel_mode: str = "1_sentinel", stream_callback=None, temperature: float = 0.7) -> Tuple[str, str]:
        """
        Processes a query with explicit separation of thinking trace and final answer.
        Returns:
            (thinking_trace: str, clean_response: str)
        """
        query_id = f"q_{uuid.uuid4().hex[:8]}"

        # Add user message to session context
        context.add_message("user", query)

        # ── Tier 1: Fast casual check ──
        if self._is_casual_tier1(query):
            domain = "casual_chat"
        else:
            # ── Tier 2: LLM Intent Classification ──
            domain = self._classify_intent(query)

        logger.info(f"[{query_id}] Classified domain: {domain}")

        query_signal = QUERY_SIGNAL(
            signal_id=query_id,
            user_input=query,
            is_casual_chat=(domain == "casual_chat"),
        )
        query_signal.freeze_and_hash()
        audit_ledger.log_signal(query_signal)

        if domain == "casual_chat":
            response = self.engine.generate_bare(
                context.get_history(),
                max_new_tokens=256,
                stream_callback=stream_callback,
            )
            context.add_message("assistant", response)
            context.set_metadata("last_domain", "casual_chat")
            return "", response

        # ── Domain Specialist Execution ──
        self.engine.set_domain(domain)
        max_tokens = DEFAULT_THINKING_MAX_TOKENS if domain in LONG_FORM_SPECIALISTS else DEFAULT_MAX_NEW_TOKENS
        system_prompt = DOMAIN_SYSTEM_PROMPTS.get(domain, f"You are a {domain} AI specialist.")

        task_signal = TASK_SIGNAL(
            signal_id=f"t_{uuid.uuid4().hex[:8]}",
            query_id=query_id,
            domain=domain,
            requires_coding=(domain in CODING_ROUTE_DOMAINS),
            context=query,
        )
        task_signal.freeze_and_hash()
        audit_ledger.log_signal(task_signal)

        # Mode 1: Bolt (No Sentinel / No Reasoning Trace)
        if sentinel_mode == "bolt":
            response = self.engine.generate(
                context.get_history(), max_new_tokens=max_tokens, system_prompt=system_prompt, stream_callback=stream_callback, temperature=temperature
            )
            thinking, clean_response = "", response
        else:
            # Mode 2 (1_sentinel) & Mode 3 (2_sentinel)
            chain_id = self.cot.begin_chain(domain, query_id)
            raw_response = self.engine.generate(
                context.get_history(),
                max_new_tokens=max_tokens,
                system_prompt=system_prompt,
                thinking_mode=True,
                cot_tracker=self.cot,
                chain_id=chain_id,
                stream_callback=stream_callback,
                temperature=temperature
            )
            thinking, clean_response = self._split_thinking(raw_response)

            # Mode 3: 2_sentinel (Deep Thinking with Pass 2 Sentinel Verification & Reflection)
            if sentinel_mode == "2_sentinel" and clean_response:
                try:
                    sentinel = self._get_sentinel()
                    status, footer, kb_passage = sentinel.verify(domain, clean_response)
                    pass2_note = f"\n\n── Pass 2: Sentinel Verification ({status}) ──\n{footer}"
                    if kb_passage:
                        pass2_note += f"\nMatched KB Evidence: {kb_passage[:300]}"
                    if status == "FLAG" and kb_passage:
                        reflection_prompt = [
                            {
                                "role": "system",
                                "content": "You are the SABER Sentinel Reviewer. Refine the draft answer using the verified evidence without losing structure.",
                            },
                            {
                                "role": "user",
                                "content": f"Query: {query}\n\nDraft Answer:\n{clean_response}\n\nVerified Evidence:\n{kb_passage}\n\nProvide the verified, corrected final answer:",
                            },
                        ]
                        clean_response = self.engine.generate_bare(
                            reflection_prompt, max_new_tokens=max_tokens, temperature=0.3, quiet=True
                        )
                        pass2_note += "\nRefined answer based on Sentinel evidence."
                    thinking = (thinking + pass2_note).strip()
                except Exception as e:
                    logger.warning(f"[{query_id}] 2_sentinel verification pass failed: {e}")

        output_signal = OUTPUT_SIGNAL(
            signal_id=f"o_{uuid.uuid4().hex[:8]}",
            query_id=query_id,
            final_response=clean_response[:200],
            footer=f"SABER Specialist: {domain} ({sentinel_mode})",
        )
        output_signal.freeze_and_hash()
        audit_ledger.log_signal(output_signal)

        context.add_message("assistant", clean_response)
        context.set_metadata("last_domain", domain)
        return thinking, clean_response

    def _execute_specialist(self, domain: str, context: SessionContext, query_id: str) -> str:
        """Execute inference through a specialist adapter with CoT tracking."""
        self.engine.set_domain(domain)
        chain_id = self.cot.begin_chain(domain, query_id)

        max_tokens = DEFAULT_THINKING_MAX_TOKENS if domain in LONG_FORM_SPECIALISTS else DEFAULT_MAX_NEW_TOKENS
        system_prompt = DOMAIN_SYSTEM_PROMPTS.get(domain, f"You are a {domain} AI specialist.")
        messages = context.get_history()

        response = self.engine.generate(
            messages, max_new_tokens=max_tokens, system_prompt=system_prompt
        )

        self.cot.add_step(chain_id, "ANALYZE", response[:500], confidence=0.9)
        self.cot.conclude(chain_id, response[:200])

        footer = f"\n\n⚡ SABER Specialist: {domain}"

        output_signal = OUTPUT_SIGNAL(
            signal_id=f"o_{uuid.uuid4().hex[:8]}",
            query_id=query_id,
            final_response=response[:200],
            footer=footer,
        )
        output_signal.freeze_and_hash()
        audit_ledger.log_signal(output_signal)

        return response + footer

    def get_routed_domain(self, query: str) -> str:
        """Public utility: classify a query without executing it."""
        if self._is_casual_tier1(query):
            return "casual_chat"
        return self._classify_intent(query)
