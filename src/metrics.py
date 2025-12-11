import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Tuple

from src.utils import ChatInput, ContextInput, LOGGER

class TextMetrics:
    """
    Calculates Relevance and Completeness scores using TF-IDF and Cosine Similarity.
    """
    
    def __init__(self):
        # A new vectorizer is created for each evaluation to avoid
        # shared vocabulary growth across different API calls.
        pass

    def _get_score(self, doc1: str, doc2: str) -> float:
        """
        Calculates the Cosine Similarity between two documents based on TF-IDF.
        Score is in the range [0.0, 1.0].
        """
        try:
            # Initialize a new vectorizer
            vectorizer = TfidfVectorizer()
            
            # Fit and transform the documents together
            tfidf_matrix = vectorizer.fit_transform([doc1, doc2])
            
            # Calculate cosine similarity
            similarity_matrix = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
            
            # The result is a 1x1 matrix, extract the single score
            score = similarity_matrix[0][0]
            
            return max(0.0, min(1.0, float(score))) # Ensure score is between 0 and 1

        except Exception as e:
            LOGGER.error(f"TF-IDF similarity error: {e}")
            return 0.0

    def calculate_scores(self, chat_data: ChatInput, context_data: ContextInput) -> Tuple[float, float]:
        """
        Calculates the Relevance and Completeness scores.
        
        :param chat_data: The user message and LLM response.
        :param context_data: The retrieved context vectors.
        :return: A tuple of (relevance_score, completeness_score).
        """
        try:
            user_msg = chat_data.user_message
            llm_resp = chat_data.llm_response
            context_text = " ".join([c.text for c in context_data.context_vectors])

            # 1. Relevance Score: How relevant is the LLM Response to the User's Message?
            # Measures keyword overlap between prompt and response.
            relevance_score = self._get_score(user_msg, llm_resp)

            # 2. Completeness Score: How much of the Context is covered by the LLM Response?
            # Measures keyword overlap between context and response.
            completeness_score = self._get_score(context_text, llm_resp)

            LOGGER.info(
                "Relevance and Completeness scores calculated.",
                extra={"logger_data": {
                    "relevance_score": relevance_score,
                    "completeness_score": completeness_score
                }}
            )
            return relevance_score, completeness_score

        except Exception as e:
            LOGGER.error(f"Critical error in TextMetrics calculation: {e}")
            return 0.0, 0.0