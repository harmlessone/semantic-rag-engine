from contextlib import asynccontextmanager
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from service import build_service

def create_app(factory=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.service=(factory or (lambda:build_service(os.getenv("INDEX_PATH","vectors.db"),generate=os.getenv("ENABLE_GENERATION")=="1")))()
        yield
    app=FastAPI(title="Knowledge retrieval API",lifespan=lifespan)
    @app.get("/health")
    def health():
        return {"status":"ready"}
    @app.post("/query")
    def query(request:Query):
        try:
            return app.state.service.answer(request.question,request.k)
        except ValueError as exc:
            raise HTTPException(422,"Invalid query or generator response") from exc
        except Exception as exc:
            raise HTTPException(503,"Retrieval service unavailable") from exc
    return app

class Query(BaseModel):
    question:str=Field(min_length=1,max_length=2000)
    k:int=Field(default=3,ge=1,le=10)

app=create_app()
