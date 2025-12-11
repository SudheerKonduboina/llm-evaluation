import json
from typing import Dict, Any

from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import JSONResponse
from fastapi.concurrency import run_in_threadpool
from sentence_transformers import SentenceTransformer

from src.utils import setup_logging, EvaluationRequest
from src.evaluator import Evaluator
from src.rag_checker import load_sentence_transformer

# --- Global Initialization ---
logger = setup_logging("FastAPIServer")

# Load the model once at startup
try:
    SENTENCE_TRANSFORMER_MODEL: SentenceTransformer = load_sentence_transformer()
    logger.info("Application dependencies (SentenceTransformer) initialized.")
except Exception as e:
    logger.critical(f"Fatal error during model loading: {e}")
    # Application will crash if model loading fails, which is desired for a critical dependency.
    raise

# Initialize the FastAPI app
app = FastAPI(
    title="LLM Evaluation Pipeline",
    version="1.0.0",
    description="Real-time microservice for evaluating LLM responses."
)

# Initialize the Evaluator instance with the pre-loaded model
# This uses the dependency injection principle to share the heavy model.
evaluator = Evaluator(model=SENTENCE_TRANSFORMER_MODEL)

# --- Dependency Injection Functions ---
# Note: For simple global dependencies like the evaluator, 
# using a global instance is common in FastAPI.

def get_evaluator() -> Evaluator:
    """Dependency that returns the initialized Evaluator instance."""
    return evaluator

# --- Middleware/Exception Handlers ---

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    """Custom handler for FastAPI's HTTPException."""
    logger.error(f"HTTP Error: {exc.status_code} - {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={"status": "error", "message": exc.detail},
    )

@app.exception_handler(json.JSONDecodeError)
async def json_decode_error_handler(request, exc: json.JSONDecodeError):
    """Custom handler for invalid JSON body."""
    logger.error(f"JSON Decode Error: {exc.msg}")
    return JSONResponse(
        status_code=400,
        content={"status": "error", "message": "Invalid JSON format in request body."},
    )

@app.exception_handler(Exception)
async def generic_exception_handler(request, exc: Exception):
    """Generic error handler for unhandled exceptions."""
    logger.error(f"Unhandled Server Error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"status": "error", "message": "Internal Server Error"},
    )

# --- Routes ---

@app.post("/evaluate", response_model=Dict[str, Any], status_code=200)
async def evaluate_llm_response(
    request_data: EvaluationRequest,
    evaluator_instance: Evaluator = Depends(get_evaluator)
):
    """
    Main endpoint to run the real-time LLM evaluation pipeline.
    The blocking evaluation logic is executed in a worker thread.
    """
    logger.info("Received request for evaluation.")
    
    # Run the blocking evaluation logic in a separate thread to not block the ASGI event loop
    result = await run_in_threadpool(
        evaluator_instance.run_evaluation, 
        chat_data=request_data.chat, 
        context_data=request_data.context
    )
    
    if result and result.get("status") == "error":
        # Raise an HTTPException if the evaluation logic reported an error
        raise HTTPException(status_code=500, detail=result.get("message", "Evaluation Pipeline Error"))
        
    return result

# --- Health Check ---

@app.get("/health")
async def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "service": "llm-evaluation-pipeline"}