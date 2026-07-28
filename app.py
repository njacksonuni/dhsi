"""
Minimal Ollama chat web app.

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload

Then open http://localhost:8000 in your browser.
"""
import os
import json

import httpx
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse

OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "minimax-m3:cloud")

app = FastAPI()


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/tags")
async def tags() -> dict:
    """Proxy to Ollama so the UI can show connection/model status."""
    async with httpx.AsyncClient(timeout=5.0) as client:
        r = await client.get(f"{OLLAMA}/api/tags")
        r.raise_for_status()
        return r.json()


@app.post("/chat")
async def chat(payload: dict) -> StreamingResponse:
    """Stream a chat completion from Ollama, passing the NDJSON straight through."""
    messages = payload.get("messages", [])

    async def generate():
        async with httpx.AsyncClient(timeout=None) as client:
            try:
                async with client.stream(
                    "POST",
                    f"{OLLAMA}/api/chat",
                    json={"model": MODEL, "messages": messages, "stream": True},
                ) as r:
                    r.raise_for_status()
                    async for line in r.aiter_lines():
                        if line.strip():
                            yield line + "\n"
            except httpx.HTTPError as e:
                yield json.dumps({"error": str(e)}) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")
