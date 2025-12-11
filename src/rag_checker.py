import numpy as np
from sentence_transformers import SentenceTransformer
from typing import Optional

from src.utils import ChatInput, ContextInput, LOGGER

# Global variable to hold the loaded model
MODEL: Optional[SentenceTransformer] = None
MODEL_NAME = 'all-MiniLM-L6-v2'

def load_sentence_transformer() -> SentenceTransformer:
    """Loads the SentenceTransformer model once."""
    global MODEL
    if MODEL is None:
        LOGGER.info(f"Loading SentenceTransformer model: {MODEL_NAME}")
        try:
            # Use CPU for deployment, avoid GPU dependency
            MODEL = SentenceTransformer(MODEL_NAME, device='cpu')
            LOGGER.info("SentenceTransformer model loaded successfully.")
        except Exception as e:
            LOGGER.critical(f"Failed to load SentenceTransformer model: {e}")
            raise
    return MODEL

class HallucinationChecker:
    """
    Calculates a RAG-based factual accuracy (Hallucination) score 
    using SentenceTransformer embeddings and Cosine Similarity.
    """
    
    def __init__(self, model: SentenceTransformer):
        """Initializes with the pre-loaded SentenceTransformer model."""
        self.model = model

    def calculate_hallucination_score(self, chat_data: ChatInput, context_data: ContextInput) -> float:
        """
        Calculates the Hallucination Score based on the similarity between 
        LLM Response and RAG Context.
        """
        try:
            llm_resp = chat_data.llm_response.strip()
            
            # Combine all context into one clean document
            context_texts = [c.text for c in context_data.context_vectors]
            full_context = " ".join(c.strip() for c in context_texts).strip() 
            
            # --- CRITICAL FIX: Handle empty string edge case ---
            # If the response or the context is empty/whitespace only, the factual accuracy is 0.
            if not llm_resp or not full_context:
                LOGGER.warning("LLM response or RAG context is empty. Hallucination score defaulting to 0.0.")
                return 0.0
            # ----------------------------------------------------
            
            # Embed the response and the context
            embeddings = self.model.encode([llm_resp, full_context], convert_to_tensor=False)
            
            # Separate embeddings
            resp_embedding = embeddings[0].reshape(1, -1)
            context_embedding = embeddings[1].reshape(1, -1)
            
            # Calculate Cosine Similarity
            dot_product = np.dot(resp_embedding[0], context_embedding[0])
            norm_a = np.linalg.norm(resp_embedding[0])
            norm_b = np.linalg.norm(context_embedding[0])
            
            if norm_a == 0 or norm_b == 0:
                score = 0.0
            else:
                score = dot_product / (norm_a * norm_b)
            
            # Normalize to [0.0, 1.0] and cast to float
            hallucination_score = max(0.0, min(1.0, float(score)))

            LOGGER.info(
                "Hallucination score calculated.",
                extra={"logger_data": {"hallucination_score": hallucination_score}}
            )
            return hallucination_score

        except Exception as e:
            LOGGER.error(f"Error during hallucination check: {e}")
            return 0.0