import time
from collections import defaultdict, deque
from contextlib import closing

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import agent
import db
import extract

app = FastAPI(title="PlacementLens")
hits = defaultdict(deque)


def limit(request: Request, per_minute=10):
    """Small in-memory limit so a public demo cannot drain the API key."""
    ip = request.client.host if request.client else "unknown"
    now, q = time.time(), hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= per_minute:
        raise HTTPException(429, "Too many requests, try again in a minute")
    q.append(now)


class NoticeIn(BaseModel):
    text: str = Field(min_length=40, max_length=8000)


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    history: list[tuple[str, str]] = Field(default_factory=list, max_length=20)


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/notices")
def add(body: NoticeIn, request: Request):
    limit(request)
    with closing(db.connect()) as con, con:
        return db.notice(con, extract.ingest(con, body.text))


@app.post("/ask")
def ask(body: AskIn, request: Request):
    limit(request)
    with closing(db.connect()) as con:
        return agent.ask(con, body.question, body.history)
