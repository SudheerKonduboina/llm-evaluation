import uuid
from typing import Dict, Any

from sentence_transformers import SentenceTransformer

from src.utils import ChatInput, ContextInput, EvaluationResponse, EvaluationMetrics, LOGGER
from src.metrics import TextMetrics
from src.rag_checker import HallucinationChecker
from src.cost_latency import CostLatencyEstimator

class Evaluator:
    """
    The main orchestration class for the LLM Evaluation Pipeline.
    It takes the necessary dependencies (SentenceTransformer model) 
    and runs all metrics.
    """
    
    def __init__(self, model: SentenceTransformer):
        """Initializes all metric components using dependency injection."""
        self.text_metrics = TextMetrics()
        self.hallucination_checker = HallucinationChecker(model=model)
        self.cost_latency_estimator = CostLatencyEstimator()
        
    def run_evaluation(self, chat_data: ChatInput, context_data: ContextInput) -> Dict[str, Any]:
        """
        Runs the full evaluation suite and returns a structured response.
        This method is designed to be run inside a worker threadpool.
        """
        # Start latency timer
        self.cost_latency_estimator.start_timer()
        
        evaluation_id = str(uuid.uuid4())
        
        try:
            # --- 1. Latency & Cost ---
            input_tokens, output_tokens, token_cost_usd = self.cost_latency_estimator.estimate_cost(chat_data)

            # --- 2. TF-IDF Metrics (Relevance & Completeness) ---
            relevance_score, completeness_score = self.text_metrics.calculate_scores(chat_data, context_data)
            
            # --- 3. Hallucination Check (SentenceTransformer) ---
            hallucination_score = self.hallucination_checker.calculate_hallucination_score(chat_data, context_data)
            
            # --- 4. Final Latency Measurement ---
            latency_ms = self.cost_latency_estimator.stop_timer()

            # --- 5. Assemble Results ---
            metrics = EvaluationMetrics(
                relevance_score=relevance_score,
                completeness_score=completeness_score,
                hallucination_score=hallucination_score,
                latency_ms=latency_ms,
                token_cost_usd=token_cost_usd
            )
            
            response = EvaluationResponse(
                evaluation_id=evaluation_id,
                status="success",
                metrics=metrics
            )
            
            LOGGER.info(
                "Evaluation complete.",
                extra={
                    "logger_data": {
                        "evaluation_id": evaluation_id,
                        "relevance": relevance_score,
                        "completeness": completeness_score,
                        "hallucination": hallucination_score,
                        "latency_ms": latency_ms,
                        "cost_usd": token_cost_usd,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens
                    }
                }
            )
            
            return response.model_dump()
            
        except Exception as e:
            latency_ms = self.cost_latency_estimator.stop_timer() if self.cost_latency_estimator.start_time else 0.0
            
            LOGGER.error(
                f"Evaluation failed: {e}",
                extra={"logger_data": {"evaluation_id": evaluation_id, "error": str(e), "latency_ms": latency_ms}}
            )
            
            # Return an error response structure
            return {
                "evaluation_id": evaluation_id,
                "status": "error",
                "message": f"An internal error occurred: {e}",
                "metrics": None
            }