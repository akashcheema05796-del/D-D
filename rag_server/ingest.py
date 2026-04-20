"""
DnD RAG — Ingest pipeline
=========================
Reads the D&D markdown source, chunks it, embeds it, and writes a fresh
ChromaDB store compatible with chromadb 1.x (Rust HNSW backend).

Run once to build the vector DB, then start server.py.

Usage
-----
    # from project root (DNDAI/DNDAI/)
    python rag_server/ingest.py

    # Custom paths
    python rag_server/ingest.py \
        --source "C:/path/to/DnD.md" \
        --chroma-dir "./chroma_db"

Expected runtime: 20-40 min on CPU (18K embeddings via all-MiniLM-L6-v2)
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

# ── Ensure project root is on sys.path ────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag_server.store import (   # noqa: E402
    HierarchicalChunker,
    DnDVectorStore,
    _estimate_tokens,
)

# ── Defaults ───────────────────────────────────────────────────────────────────
DEFAULT_SOURCE    = str(_PROJECT_ROOT.parent / "DnD Second edition, all 26 books.md")
DEFAULT_CHROMA    = str(_PROJECT_ROOT / "chroma_db")
CHILD_MAX_TOKENS  = 256
CHILD_MIN_TOKENS  = 30
BATCH_SIZE        = 200


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ingest D&D markdown into ChromaDB")
    p.add_argument("--source",     default=DEFAULT_SOURCE, help="Path to .md source file")
    p.add_argument("--chroma-dir", default=DEFAULT_CHROMA, help="ChromaDB output directory")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Upsert batch size")
    return p.parse_args()


def print_stats(children, parents) -> None:
    type_counts = Counter(c.content_type for c in children)
    token_vals  = [c.tokens for c in children]
    print("\n── Chunk statistics ──────────────────────────────────────")
    print(f"  Parents  : {len(parents):,}")
    print(f"  Children : {len(children):,}")
    print(f"  Types    : {dict(type_counts)}")
    print(f"  Tokens   — avg: {statistics.mean(token_vals):.0f}  "
          f"median: {statistics.median(token_vals):.0f}  "
          f"min: {min(token_vals)}  max: {max(token_vals)}")
    buckets = {"<50": 0, "50-128": 0, "128-256": 0, "256-512": 0, "512+": 0}
    for t in token_vals:
        if   t <  50:  buckets["<50"]     += 1
        elif t < 128:  buckets["50-128"]  += 1
        elif t < 256:  buckets["128-256"] += 1
        elif t < 512:  buckets["256-512"] += 1
        else:          buckets["512+"]    += 1
    print("  Size distribution:")
    for label, count in buckets.items():
        bar = "█" * (count // max(len(children) // 40, 1))
        print(f"    {label:>8}: {count:>5}  {bar}")


def main() -> None:
    args = parse_args()
    source_path = Path(args.source)
    chroma_dir  = args.chroma_dir

    # ── 1. Load source ─────────────────────────────────────────────────────────
    if not source_path.exists():
        print(f"ERROR: Source file not found: {source_path}", file=sys.stderr)
        print("Set --source to the path of your D&D markdown file.", file=sys.stderr)
        sys.exit(1)

    print(f"[1/4] Loading source: {source_path}")
    text = source_path.read_text(encoding="utf-8")
    print(f"      {len(text):,} chars, {text.count(chr(10)):,} lines")

    # ── 2. Chunk ───────────────────────────────────────────────────────────────
    print(f"\n[2/4] Chunking  (child_max={CHILD_MAX_TOKENS} tokens, child_min={CHILD_MIN_TOKENS})...")
    chunker = HierarchicalChunker(
        child_max_tokens=CHILD_MAX_TOKENS,
        child_min_tokens=CHILD_MIN_TOKENS,
        drop_empty_sections=True,
    )
    t0 = time.time()
    parents, children = chunker.chunk(text)
    print(f"      Done in {time.time() - t0:.1f}s")
    print_stats(children, parents)

    # ── 3. Ingest into ChromaDB ────────────────────────────────────────────────
    print(f"\n[3/4] Ingesting into ChromaDB at: {chroma_dir}")
    print(f"      This uses ChromaDB's default all-MiniLM-L6-v2 embedding model.")
    print(f"      Estimated time on CPU: {len(children) // 500} – {len(children) // 300} min")
    print(f"      (model downloads ~80 MB on first run)\n")

    store = DnDVectorStore(persist_dir=chroma_dir)

    # Warn if existing collections already have data
    existing = store.stats()
    if existing["children"] > 0:
        print(f"      WARNING: existing DB has {existing['children']:,} children, {existing['parents']:,} parents.")
        answer = input("      Overwrite? (upsert will deduplicate by ID) [y/N]: ").strip().lower()
        if answer != "y":
            print("      Aborted.")
            sys.exit(0)

    t0 = time.time()
    counts = store.ingest(parents, children, batch_size=args.batch_size)
    elapsed = time.time() - t0
    print(f"\n      Ingested in {elapsed:.0f}s  ({elapsed/60:.1f} min)")

    # ── 4. Verify ──────────────────────────────────────────────────────────────
    print(f"\n[4/4] Verifying store...")
    stats = store.stats()
    print(f"      children: {stats['children']:,}")
    print(f"      parents:  {stats['parents']:,}")

    print(f"\n      Running test query: 'What does Fireball do?'")
    ctx = store.build_context(
        "What does Fireball do?",
        top_k=3,
        content_type_boost="spell",
    )
    print(f"      Context returned: {len(ctx):,} chars")
    print(f"\n✓ Ingest complete. Start the server with:")
    print(f"  python rag_server/server.py")


if __name__ == "__main__":
    main()
