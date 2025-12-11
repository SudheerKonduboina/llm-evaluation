#  LLM Evaluation Microservice Pipeline

This repository contains a high-performance, real-time microservice and CLI tool for evaluating Large Language Model (LLM) responses against provided factual context. It measures key metrics essential for RAG (Retrieval-Augmented Generation) systems: **Relevance**, **Completeness**, and **Hallucination Score**.

The architecture uses FastAPI and Uvicorn for low-latency API calls and leverages efficient CPU-based models (TF-IDF and Sentence Transformers) for rapid evaluation.

---

##  Features

* **Real-time Metrics:** Calculates quantitative scores (0.0 to 1.0) for Hallucination, Relevance, and Completeness.
* **High Performance:** Optimized for latency under 100ms using asynchronous programming (FastAPI + Uvicorn).
* **Production-Ready:** Includes Pydantic validation, logging, and robust error handling for empty/invalid inputs.
* **Dual Mode:** Supports both a **Web API (FastAPI)** for integration and a **Command Line Interface (CLI)** for batch/offline testing.

##  Prerequisites

You must have **Python 3.9+** installed on your system.

### 1. Project Setup

Open your terminal or command prompt, navigate to the project root directory (`llm-eval/`), and run the following commands to set up the environment:

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv

# 2. Activate the virtual environment
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# 3. Install all required dependencies
pip install -r requirements.txt

# 4. Run the project in 2 methods
# 1. Method 1: Running as a Real-Time API (FastAPI)

# Step 1. Start the Server

uvicorn app:app --host 0.0.0.0 --port 8000

# Step 2. Access Documentation (Swagger UI)

http://127.0.0.1:8000/docs

# Step 3. Test the API (using PowerShell/cURL)

# In a new terminal window (ensure the server is running in the first one)
Invoke-RestMethod -Uri [http://127.0.0.1:8000/evaluate](http://127.0.0.1:8000/evaluate) -Method POST -ContentType 'application/json' -Body (Get-Content request_body.json -Raw)

# Expected Output
{
  "evaluation_id": "...",
  "status": "success",
  "metrics": {
    "relevance_score": 0.328...,
    "completeness_score": 0.518...,
    "hallucination_score": 0.905...,
    "latency_ms": 75.45,
    "token_cost_usd": 0.00000X }
}

# Method 2: Running as a Command Line Tool (CLI)
# Step 1. Execute the CLI
# Run the script directly using the Python interpreter:

python run_cli.py

# Expected Output:
# You will see detailed log messages followed by the final, formatted JSON output, confirming successful execution:
--- Evaluation Results ---
{
  "evaluation_id": "...",
  "status": "success",
  "metrics": {
    "relevance_score": 0.3288...,
    "completeness_score": 0.5188...,
    "hallucination_score": 0.9050...,
    "latency_ms": 15.01,
    "token_cost_usd": 2.517e-05 }
}
--------------------------
# ✅ Pipeline execution successful.

# Verification (Running Unit Tests)
# To verify the metric logic and edge case handling (empty inputs, perfect matches), you can run the built-in unit test suite using pytest.

pytest -q

# Expected Output:
# 3 passed, 3 warnings in XX.XXs
# This confirms all core metric calculations are deterministic and correct.