import logging
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from saber.specialist import SpecialistEngine
from saber.orchestrator import Orchestrator
from saber.context import SessionContext

logger = logging.getLogger("SABER_lm_eval")

@register_model("saber")
class SaberLM(LM):
    def __init__(self, domain="casual_chat", **kwargs):
        super().__init__()
        self.domain = domain
        logger.info(f"Initializing full SABER Orchestrator wrapper for domain: {domain}")
        
        self.engine = SpecialistEngine()
        self.engine.load_base_model()
        self.orchestrator = Orchestrator(self.engine)

    def loglikelihood(self, requests):
        logger.warning("loglikelihood() called, returning stub values.")
        res = []
        for req in requests:
            res.append((0.0, False))
        return res

    def loglikelihood_rolling(self, requests):
        logger.warning("loglikelihood_rolling() called, returning stub values.")
        return []

    def generate_until(self, requests):
        """
        Main entry point for generative benchmarks. Routes through full SABER Orchestrator.
        """
        res = []
        for idx, req in enumerate(requests):
            context_str = req.args[0]
            context = SessionContext()
            
            try:
                thinking, output = self.orchestrator.process_with_thinking(
                    context_str, context, sentinel_mode="1_sentinel"
                )
                res.append(output)
            except Exception as e:
                logger.error(f"Generation failed: {e}")
                res.append("")
                
        return res
