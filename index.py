"""Persistent SQLite vector store with explicit embedding identity."""
import json
import sqlite3
from contextlib import closing
import numpy as np

class Index:
    def __init__(self,path,model_id):
        self.path=str(path)
        self.model_id=model_id
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, source TEXT, body TEXT, embedding TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT)")
            row=db.execute("SELECT value FROM metadata WHERE key='model'").fetchone()
            if row and row[0]!=model_id:
                raise ValueError("Embedding model mismatch; rebuild index")
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('model',?)",(model_id,))
    def replace(self,rows,vectors):
        if len(rows)!=len(vectors):
            raise ValueError("row/vector count mismatch")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM chunks")
            db.executemany("INSERT INTO chunks(source,body,embedding) VALUES (?,?,?)",[(r["source"],r["text"],json.dumps(np.asarray(v).tolist())) for r,v in zip(rows,vectors)])
    def search(self,vector,k=3):
        with closing(sqlite3.connect(self.path)) as db:
            rows=db.execute("SELECT source,body,embedding FROM chunks ORDER BY id").fetchall()
        if not rows:
            return []
        q=np.asarray(vector,dtype=float)
        m=np.asarray([json.loads(r[2]) for r in rows],dtype=float)
        scores=(m@q)/np.maximum(np.linalg.norm(m,axis=1)*np.linalg.norm(q),1e-12)
        order=np.argsort(-scores,kind="stable")[:k]
        return [{"source":rows[i][0],"text":rows[i][1],"score":float(scores[i])} for i in order]
