import time
from typing import Tuple

from src.utils import ChatInput, LOGGER

# --- Cost/Token Constants ---
# Simplified model for cost estimation based on tokens (e.g., Llama 7B)
# These are placeholder values and should be updated based on the target LLM API
COST_PER_INPUT_TOKEN_USD = 0.00000015  # $0.15 per 1M tokens (e.g., input)
COST_PER_OUTPUT_TOKEN_USD = 0.00000022 # $0.22 per 1M tokens (e.g., output)

class CostLatencyEstimator:
    """
    Handles latency measurement and token-based cost estimation.
    """
    def __init__(self):
        self.start_time = None

    def start_timer(self):
        """Starts the timer for latency measurement."""
        self.start_time = time.perf_counter()

    def stop_timer(self) -> float:
        """Stops the timer and returns the elapsed time in milliseconds."""
        if self.start_time is None:
            raise RuntimeError("Timer was not started. Call start_timer() first.")
        
        elapsed_time = (time.perf_counter() - self.start_time) * 1000  # Convert to milliseconds
        self.start_time = None # Reset timer
        return elapsed_time

    def estimate_cost(self, chat_data: ChatInput) -> Tuple[int, int, float]:
        """
        Estimates the token count and cost based on response length.
        
        NOTE: This uses a simple character-count / 4 approximation for tokens.
        For production, a proper tokenizer (e.g., tiktoken) should be used.
        """
        try:
            # Simple token estimation: 1 token ~= 4 characters
            # User message is 'input' context for the LLM
            input_tokens = len(chat_data.user_message) // 4
            # LLM response is 'output' tokens
            output_tokens = len(chat_data.llm_response) // 4
            
            total_cost_usd = (input_tokens * COST_PER_INPUT_TOKEN_USD) + \
                             (output_tokens * COST_PER_OUTPUT_TOKEN_USD)

            LOGGER.info(
                "Token and Cost Estimation complete.",
                extra={
                    "logger_data": {
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "estimated_cost_usd": total_cost_usd
                    }
                }
            )
            return input_tokens, output_tokens, total_cost_usd

        except Exception as e:
            LOGGER.error(f"Error during cost estimation: {e}")
            return 0, 0, 0.0