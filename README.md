# Semantic RAG Engine
A business knowledge assistant reference implementation with persistent semantic retrieval, optional LLM generation, source IDs, abstention and a FastAPI interface.

```mermaid
flowchart LR
  D[Policy documents] --> E[MiniLM embeddings] --> S[(SQLite index)]
  Q[Question] --> V[Query embedding] --> S --> F[Score filter] --> G[Optional LLM]
  F --> R[Evidence or abstention]
  G --> C[Citation validation] --> R
```
## Run
```sh
pip install -r requirements.txt
python persistent.py --ingest docs
python evaluate.py
uvicorn api:app --host 127.0.0.1 --port 8000
```
Open /docs and POST /query with {"question":"How do I reset my password?"}. Retrieval is the default; set ENABLE_GENERATION=1 and OPENAI_API_KEY for generation. The threshold is a heuristic, not calibrated confidence. Citation IDs are validated but semantic faithfulness and prompt-injection resistance are not guaranteed. No private documents are included. SQLite exact scan is intended for small collections. The evaluation uses 16 synthetic answerable questions and two unrelated questions; not a production benchmark. CI generates a report; inspect Actions for actual results. Docker runs offline unit tests; model downloads require network access. No public deployment is claimed.
