# Semantic RAG with source attribution
Architecture: text ingestion -> overlapping chunks -> MiniLM embeddings -> persistent SQLite vector store -> exact cosine retrieval -> optional grounded LLM answer. The SQLite index persists embeddings and source text across runs; it performs an exact scan rather than approximate nearest-neighbor search. Embedding model identity is checked before reopening.

```sh
pip install -r requirements.txt
python persistent.py --ingest docs
python persistent.py --query "How do I reset my password?"
python app.py --evaluate
python app.py "How do I reset my password?" --generate
pytest -q
```
Generation needs OPENAI_API_KEY. First embedding run downloads model weights. Synthetic policy documents and the three-question retrieval benchmark are intentionally small. The persistent retrieval CLI is independent of the optional generation CLI. Unit tests exercise persistence and ranking without external APIs. No end-to-end generation or dense retrieval accuracy is claimed until actually run. Production work includes larger held-out corpus, access controls, answer faithfulness and prompt-injection testing, and approximate search for scale.
