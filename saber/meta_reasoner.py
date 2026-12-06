import logging
from typing import List, Dict

from saber.specialist import SpecialistEngine
from saber.config import DOMAIN_SYSTEM_PROMPTS

logger = logging.getLogger("SABER_MetaReasoner")

SYNTHESIS_PROMPT = """You are the SABER Meta Reasoner. Multiple domain specialists have provided their tool-verified analyses of the same query. Your job is to:

1. Carefully read the original user's prompt and the provided context.
2. Ensure you keep all verified facts, exact numbers, and critical info provided by the specialists in their answers.
3. Keep the individual contexts properly and precisely compile the answers together into one cohesive, single final response.
4. Make sure your final response is crafted directly in the context of the user's original query. Do not just summarize the specialists; actually answer the user's question using their combined knowledge.
5. IF the user's query is a multiple-choice question, you MUST conclude your response with a final line stating exactly: "Final Answer: [Letter]". Pay extreme attention to the exact mapping of options if the question cross-maps lowercase options to uppercase letters (e.g. if A points to c, and c is correct, output Final Answer: A).

Do NOT simply concatenate the responses. Produce a unified, factual answer that reads as one expert analysis.

USER QUERY:
{query}

SPECIALIST RESPONSES:
{specialist_outputs}

SYNTHESIZED RESPONSE:"""


class MetaReasoner:
    """
    The Orchestrator's synthesis engine. Analyzes incoming complex tasks,
    determines which Domain Specialists need to be invoked, aggregates their
    individual CoT (Chain of Thought) claims, and synthesizes a final, verified
    response using the bare base model.
    
    Note: Coding Sector output BYPASSES the Meta Reasoner entirely.
    """

    def __init__(self, engine: SpecialistEngine):
        self.engine = engine

    def synthesize(self, query: str, specialist_responses: Dict[str, str]) -> str:
        """
        Synthesize conflicting or complementary claims from multiple specialists
        into a cohesive final output using the bare base model.
        
        Args:
            query: The original user query.
            specialist_responses: Dict mapping domain names to their responses.
        
        Returns:
            A single synthesized response string.
        """
        if len(specialist_responses) == 0:
            return "No specialist responses to synthesize."

        if len(specialist_responses) == 1:
            # Single specialist — no synthesis needed, return directly
            domain, response = next(iter(specialist_responses.items()))
            return response

        # Format specialist outputs for the synthesis prompt
        formatted_outputs = ""
        for domain, response in specialist_responses.items():
            formatted_outputs += f"\n--- {domain.upper()} SPECIALIST ---\n{response}\n"

        synthesis_prompt = SYNTHESIS_PROMPT.format(
            query=query,
            specialist_outputs=formatted_outputs,
        )

        messages = [{"role": "user", "content": synthesis_prompt}]

        logger.info(f"Synthesizing {len(specialist_responses)} specialist responses...")
        synthesized = self.engine.generate_bare(messages, max_new_tokens=1024, temperature=0.3)

        return synthesized

    def multi_specialist_query(self, query: str, domains: List[str]) -> str:
        """
        Execute a query across multiple specialists and synthesize the results.
        
        Args:
            query: The user's query.
            domains: List of domain names to query.
            
        Returns:
            Synthesized response from all specialists.
        """
        specialist_responses = {}

        for domain in domains:
            logger.info(f"Querying specialist: {domain}")
            try:
                system_prompt = DOMAIN_SYSTEM_PROMPTS.get(domain, f"You are a {domain} AI specialist.")
                messages = [{"role": "user", "content": query}]

                # Tell the engine the current domain so the Sentinel tool queries the right KB
                self.engine.set_domain(domain)
                response = self.engine.generate(
                    messages, max_new_tokens=4096, system_prompt=system_prompt, thinking_mode=True
                )
                specialist_responses[domain] = response
            except Exception as e:
                logger.warning(f"Failed to query specialist '{domain}': {e}")
                specialist_responses[domain] = f"[Error: {e}]"

        return self.synthesize(query, specialist_responses)

