# PlacementLens

Placement notices arrive as long chat messages. PlacementLens turns them into structured data and
answers questions such as "can my batch apply?" or "what closes next?", citing the notice.

- Structured extraction with schema validation; links are taken from the text, not the model
- Hybrid retrieval (RAG): embeddings + SQLite FTS5, merged with reciprocal rank fusion
- Tool-calling agent with follow-up context; eligibility is checked in code
- Evals for extraction accuracy and retrieval

## Run
    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    export GEMINI_API_KEY=your_key     # PowerShell: $env:GEMINI_API_KEY="your_key"
    uvicorn app:app --reload           # open http://localhost:8000
    python -m unittest                 # offline tests
    python eval.py                     # uses the API

`samples.json` holds made-up notices. This demo has no accounts: everyone using one deployment
shares the saved notices, so do not paste private information. Never commit your API key.
