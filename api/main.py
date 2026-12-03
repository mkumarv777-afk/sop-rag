"""Step 11: HTTP API over the RAG pipeline.

Run from the repo root: uvicorn api.main:app
  POST /ask     {"question": "..."} -> {"answerable", "answer", "citations"}
  GET  /health  -> {"status": "ok"}
"""
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anthropic
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.rag.answer import Answer, answer
from src.rag.rerank import rescore
from src.rag.retrieve import retrieve


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Load the models and chromadb index at start-up, so the first user
    # doesn't pay the ~7s cold start measured in Step 10.
    rescore("warm-up", retrieve("warm-up", k=10), 5)
    yield


app = FastAPI(title="Plant SOP RAG", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Question) -> Answer:
    # Plain def (not async): answer() blocks, so FastAPI runs it in a worker thread.
    try:
        return answer(body.question)
    except anthropic.APIError as e:
        raise HTTPException(status_code=502, detail="Answer service unavailable, try again.") from e
