# Quickstart — Local Setup

## Prerequisites
- Python 3.10 or higher
- Windows / macOS / Linux
- Groq API key (free tier: 100K tokens/day)

## Installation Steps

1. Clone the repository and enter the project directory
   cd second-brain

2. Create and activate a virtual environment
   python -m venv venv
   
   Windows:  venv\Scripts\activate
   macOS/Linux: source venv/bin/activate

3. Install dependencies
   pip install -r requirements.txt

4. Configure environment variables
   Copy .env.example to .env and fill in:
   - GROQ_API_KEY: your Groq API key
   - GITHUB_TOKEN: optional, for GitHub connector
   - GITHUB_REPOS: optional, comma-separated repos

5. Start the server
   uvicorn app.main:app --reload

6. Ingest sample documents
   POST http://127.0.0.1:8000/api/v1/ingest

7. Ask a question
   POST http://127.0.0.1:8000/api/v1/ask
   {"query": "What vector database are we using?"}

## Required Components
- FastAPI (API layer)
- turbovec (vector search, installed via requirements.txt)
- Groq API key (LLM provider)
- all-MiniLM-L6-v2 (embeddings, auto-downloaded)

## Verify Installation
Run the test suite:
   pytest tests/ -v
All 140 tests should pass.