import json
import os
import sys
from typing import Dict, Any

# Adjust path to include the src directory for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from sentence_transformers import SentenceTransformer
from src.evaluator import Evaluator
from src.rag_checker import load_sentence_transformer
from src.utils import EvaluationRequest, setup_logging

# --- Setup ---
LOGGER = setup_logging("LLMEvalCLI")

def load_data(chat_path: str, context_path: str) -> EvaluationRequest:
    """Loads and validates JSON data using Pydantic."""
    try:
        with open(chat_path, 'r') as f:
            chat_data = json.load(f)
        with open(context_path, 'r') as f:
            context_data = json.load(f)
            
        request_data = {
            "chat": chat_data,
            "context": context_data
        }
        
        # Validate data using the production Pydantic model
        return EvaluationRequest(**request_data)
    
    except FileNotFoundError as e:
        LOGGER.error(f"Input file not found: {e}")
        raise
    except json.JSONDecodeError as e:
        LOGGER.error(f"Invalid JSON format in input files: {e}")
        raise
    except Exception as e:
        LOGGER.error(f"Pydantic validation failed: {e}")
        raise

def run_evaluation_cli(chat_path: str, context_path: str) -> Dict[str, Any]:
    """
    Initializes the core dependencies and runs the evaluation pipeline directly.
    """
    try:
        # 1. Load Data and Validate
        request_data = load_data(chat_path, context_path)
        
        LOGGER.info("Data loaded and validated successfully.")
        
        # 2. Initialize Model and Evaluator
        # Load the model outside the evaluation loop (mimicking FastAPI's startup logic)
        model: SentenceTransformer = load_sentence_transformer()
        evaluator = Evaluator(model=model)
        
        # 3. Run Evaluation (synchronous, direct call)
        result = evaluator.run_evaluation(request_data.chat, request_data.context)
        
        return result
    
    except Exception as e:
        LOGGER.critical(f"CLI Evaluation failed catastrophically: {e}")
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    
    # Define paths to sample data files
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # NOTE: Assuming sample files are in the 'tests/' directory
    CHAT_PATH = os.path.join(base_dir, 'tests', 'sample_chat.json')
    CONTEXT_PATH = os.path.join(base_dir, 'tests', 'sample_context.json')
    
    if not os.path.exists(CHAT_PATH) or not os.path.exists(CONTEXT_PATH):
        # Fallback if running from root
        CHAT_PATH = os.path.join(base_dir, 'sample_chat.json')
        CONTEXT_PATH = os.path.join(base_dir, 'sample_context.json')

    print("\n--- Running LLM Evaluation Pipeline (CLI Mode) ---")
    
    final_result = run_evaluation_cli(CHAT_PATH, CONTEXT_PATH)
    
    print("\n--- Evaluation Results ---")
    print(json.dumps(final_result, indent=2))
    print("--------------------------\n")

    if final_result.get("status") == "success":
        print("✅ Pipeline execution successful.")
    else:
        print("❌ Pipeline execution failed.")