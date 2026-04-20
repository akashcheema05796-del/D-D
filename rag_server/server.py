"""
DnD RAG HTTP Server
===================
Wraps DnDVectorStore in a minimal Starlette app.

Endpoints
---------
POST /rag/query
    Body : {"query": "...", "top_k": 5, "content_type_boost": null, "use_parents": false}
    Reply: {"context": "...", "result_count": N}

GET  /rag/stats
    Reply: {"children": N, "parents": N, "chroma_dir": "..."}

GET  /health
    Reply: {"status": "ok"}

Usage
-----
    # from project root (DNDAI/DNDAI/)
    python rag_server/server.py

    # or via uvicorn directly
    uvicorn rag_server.server:app --host 0.0.0.0 --port 8000 --reload

The server expects a pre-built ChromaDB store at CHROMA_DIR (default: ./chroma_db).
Drop the shared chroma_db folder next to this project root, then start the server.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

# ── Ensure project root is on sys.path so `from rag_server.store import ...` works
_PROJECT_ROOT = Path(__file__).resolve().parent.parent   # DNDAI/DNDAI/
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag_server.store import DnDVectorStore   # noqa: E402

# ── Config ─────────────────────────────────────────────────────────────────────
CHROMA_DIR         = os.environ.get("CHROMA_DIR", str(_PROJECT_ROOT / "chroma_db"))
HOST               = os.environ.get("RAG_HOST", "0.0.0.0")
PORT               = int(os.environ.get("RAG_PORT", "8000"))
DEFAULT_TOP_K      = int(os.environ.get("RAG_TOP_K", "5"))
MAX_CONTEXT_TOKENS = int(os.environ.get("RAG_MAX_CONTEXT_TOKENS", "3000"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [RAG] %(levelname)s %(message)s",
)
log = logging.getLogger("rag_server")

# ── Load store once at startup ─────────────────────────────────────────────────
log.info("Loading ChromaDB store from: %s", CHROMA_DIR)
try:
    _store = DnDVectorStore(persist_dir=CHROMA_DIR)
    _stats = _store.stats()
    log.info("Store ready — children: %d, parents: %d", _stats["children"], _stats["parents"])
except Exception as exc:
    log.error("Failed to load ChromaDB store: %s", exc)
    log.error("Make sure the chroma_db folder is at: %s", CHROMA_DIR)
    log.error("Override with env var CHROMA_DIR=<path>")
    _store = None


# ── Request handlers ───────────────────────────────────────────────────────────

async def query(request: Request) -> JSONResponse:
    """POST /rag/query — return grounding context for a player query."""
    if _store is None:
        return JSONResponse(
            {"error": "Vector store not loaded. Check CHROMA_DIR and restart."},
            status_code=503,
        )

    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Request body must be valid JSON."}, status_code=400)

    query_text = (body.get("query") or "").strip()
    if not query_text:
        return JSONResponse({"error": "Field 'query' is required and must be non-empty."}, status_code=400)

    top_k               = int(body.get("top_k", DEFAULT_TOP_K))
    content_type_boost  = body.get("content_type_boost") or None   # "spell"|"table"|"list"|"prose"|null
    use_parents         = bool(body.get("use_parents", False))

    # Validate optional content_type_boost value
    valid_types = {"spell", "table", "list", "prose"}
    if content_type_boost and content_type_boost not in valid_types:
        return JSONResponse(
            {"error": f"content_type_boost must be one of {sorted(valid_types)} or null."},
            status_code=400,
        )

    log.info("Query: %r  top_k=%d  boost=%s  use_parents=%s",
             query_text[:80], top_k, content_type_boost, use_parents)

    context = _store.build_context(
        query_text=query_text,
        top_k=top_k,
        max_context_tokens=MAX_CONTEXT_TOKENS,
        content_type_boost=content_type_boost,
        use_parents=use_parents,
    )

    # Also count how many chunks contributed (non-empty sections in context)
    result_count = context.count("\n---\n") + (1 if context.strip() else 0)

    return JSONResponse({"context": context, "result_count": result_count})


async def stats(request: Request) -> JSONResponse:
    """GET /rag/stats — collection counts + config."""
    if _store is None:
        return JSONResponse(
            {"error": "Vector store not loaded.", "chroma_dir": CHROMA_DIR},
            status_code=503,
        )
    s = _store.stats()
    return JSONResponse({**s, "chroma_dir": CHROMA_DIR})


async def health(request: Request) -> JSONResponse:
    """GET /health — liveness probe."""
    return JSONResponse({"status": "ok", "store_loaded": _store is not None})


# ── App ────────────────────────────────────────────────────────────────────────

app = Starlette(
    debug=False,
    routes=[
        Route("/rag/query", query, methods=["POST"]),
        Route("/rag/stats",  stats,  methods=["GET"]),
        Route("/health",     health, methods=["GET"]),
    ],
)


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    log.info("Starting DnD RAG server on %s:%d", HOST, PORT)
    log.info("ChromaDB dir : %s", CHROMA_DIR)
    log.info("Default top_k: %d", DEFAULT_TOP_K)
    log.info("Max ctx tokens: %d", MAX_CONTEXT_TOKENS)
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
