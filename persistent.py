import argparse
import json
from pathlib import Path
from app import chunks
from index import Index

MODEL="sentence-transformers/all-MiniLM-L6-v2"

def main():
    from sentence_transformers import SentenceTransformer
    p=argparse.ArgumentParser()
    p.add_argument("--db",default="vectors.db")
    p.add_argument("--ingest",type=Path)
    p.add_argument("--query")
    args=p.parse_args()
    model=SentenceTransformer(MODEL)
    index=Index(args.db,MODEL)
    if args.ingest:
        rows=[c for f in sorted(args.ingest.glob("*.txt")) for c in chunks(f)]
        if not rows:
            p.error("No text chunks found")
        index.replace(rows,model.encode([r["text"] for r in rows],normalize_embeddings=True))
        print("Indexed",len(rows),"chunks")
    if args.query:
        print(json.dumps(index.search(model.encode(args.query,normalize_embeddings=True)),indent=2))
    if not args.ingest and not args.query:
        p.error("Provide --ingest or --query")
if __name__=="__main__":
    main()
