"""
DnD RAG — core data classes, chunker, and ChromaDB vector store.

Extracted from dnd_rag_chunking_pipeline.ipynb.
Import this module from server.py; do not run directly.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings


# ── Token estimation ───────────────────────────────────────────────────────────
# Fast approximation (~1.3 tokens per word).
# Swap for tiktoken for exact counts (tiktoken is installed in this venv).

def _estimate_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3)

# # --- Exact token counts via tiktoken (uncomment to enable) ---
# import tiktoken
# _enc = tiktoken.get_encoding("cl100k_base")
# def _estimate_tokens(text: str) -> int:
#     return len(_enc.encode(text))


# ── Content-type detection ─────────────────────────────────────────────────────

_SPELL_FIELDS = re.compile(
    r"(Range|Duration|Area of Effect|Components|Casting Time|Saving Throw)\s*:",
    re.IGNORECASE,
)


def _detect_content_type(text: str) -> str:
    """Classify a chunk as: table, spell, list, or prose."""
    lines = text.strip().split("\n")
    pipe_lines = sum(1 for l in lines if l.strip().startswith("|"))

    if pipe_lines >= 3:
        return "table"

    if len(_SPELL_FIELDS.findall(text)) >= 2:
        return "spell"

    bullet_lines = sum(
        1 for l in lines
        if re.match(r"^\s*[\*\-\u2022]\s", l) or re.match(r"^\s*\d+[\.\)]\s", l)
    )
    if bullet_lines >= 3:
        return "list"

    return "prose"


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class ParentChunk:
    """Full ## section — stored for context expansion after retrieval."""
    id: str
    header: str
    text: str
    tokens: int
    child_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "header": self.header,
            "text": self.text, "tokens": self.tokens,
            "child_ids": self.child_ids,
        }


@dataclass
class ChildChunk:
    """Paragraph-level sub-chunk — embedded in ChromaDB for retrieval."""
    id: str
    parent_id: str
    parent_header: str
    text: str
    content_type: str   # prose | table | spell | list
    tokens: int
    position: int       # ordinal within the parent (0, 1, 2 …)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "parent_id": self.parent_id,
            "parent_header": self.parent_header, "text": self.text,
            "content_type": self.content_type, "tokens": self.tokens,
            "position": self.position,
        }


# ── Chunker ────────────────────────────────────────────────────────────────────

class HierarchicalChunker:
    """
    Two-tier chunker for D&D rulebook markdown.

    Splits on ## headers into parent sections, then sub-splits each
    section body on paragraph boundaries into child chunks.

    Key behaviours:
      - Tables get 2x token budget to avoid splitting mid-row
      - Orphans (< child_min_tokens) are merged into their neighbour
      - Every child carries its parent header for retrieval context
      - Header-only sections are dropped by default (reduces noise)
    """

    def __init__(
        self,
        child_max_tokens: int = 256,
        child_min_tokens: int = 30,
        drop_empty_sections: bool = True,
    ):
        self.child_max_tokens = child_max_tokens
        self.child_min_tokens = child_min_tokens
        self.drop_empty_sections = drop_empty_sections

    def chunk(self, text: str) -> tuple[list[ParentChunk], list[ChildChunk]]:
        """Split markdown text into (parents, children)."""
        sections = self._split_sections(text)
        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []

        for idx, section in enumerate(sections):
            header, body = self._extract_header(section)
            parent_id = self._make_id(f"parent_{idx}_{header}")

            parent = ParentChunk(
                id=parent_id,
                header=header,
                text=section,
                tokens=_estimate_tokens(section),
            )

            if body.strip():
                section_children = self._split_children(
                    body=body, header=header,
                    parent_id=parent_id, parent_index=idx,
                )
                parent.child_ids = [c.id for c in section_children]
                children.extend(section_children)
            elif not self.drop_empty_sections:
                child_id = self._make_id(f"child_{idx}_0_{header}")
                child = ChildChunk(
                    id=child_id, parent_id=parent_id,
                    parent_header=header, text=header,
                    content_type="prose",
                    tokens=_estimate_tokens(header), position=0,
                )
                parent.child_ids = [child_id]
                children.append(child)
            else:
                continue  # drop header-only sections

            parents.append(parent)

        return parents, children

    # ── Internal helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _split_sections(text: str) -> list[str]:
        sections = re.split(r"(?=^## )", text, flags=re.MULTILINE)
        return [s.strip() for s in sections if s.strip()]

    @staticmethod
    def _extract_header(section: str) -> tuple[str, str]:
        lines = section.split("\n", 1)
        header = lines[0].strip()
        body = lines[1] if len(lines) > 1 else ""
        return header, body

    @staticmethod
    def _make_id(seed: str) -> str:
        return hashlib.sha256(seed.encode()).hexdigest()[:12]

    def _split_children(
        self, body: str, header: str,
        parent_id: str, parent_index: int,
    ) -> list[ChildChunk]:
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        if not paragraphs:
            return []

        raw_children: list[str] = []
        current = ""

        for para in paragraphs:
            candidate = f"{current}\n\n{para}" if current else para
            ctype = _detect_content_type(candidate)
            budget = self.child_max_tokens * (2 if ctype == "table" else 1)

            if _estimate_tokens(candidate) > budget and current:
                raw_children.append(current.strip())
                current = para
            else:
                current = candidate

        if current.strip():
            raw_children.append(current.strip())

        # Merge orphans (< child_min_tokens) into the previous chunk
        merged: list[str] = []
        for chunk_text in raw_children:
            if merged and _estimate_tokens(chunk_text) < self.child_min_tokens:
                merged[-1] = f"{merged[-1]}\n\n{chunk_text}"
            else:
                merged.append(chunk_text)

        children: list[ChildChunk] = []
        for pos, chunk_text in enumerate(merged):
            full_text = f"{header}\n\n{chunk_text}"
            content_type = _detect_content_type(chunk_text)
            child_id = self._make_id(f"child_{parent_index}_{pos}_{header}")

            children.append(ChildChunk(
                id=child_id, parent_id=parent_id,
                parent_header=header, text=full_text,
                content_type=content_type,
                tokens=_estimate_tokens(full_text),
                position=pos,
            ))

        return children


# ── Vector store ───────────────────────────────────────────────────────────────

class DnDVectorStore:
    """
    Two-collection ChromaDB store for hierarchical retrieval.

    - children collection: embedded and searched via cosine similarity
    - parents collection: stored for ID-based lookup (context expansion)

    Supports:
      - content_type_filter: hard filter (only return chunks of this type)
      - content_type_boost: soft boost (retrieve 3x, re-rank, trim)
      - parent expansion: fetch full section for each result
      - build_context: assemble token-budgeted context string for LLM prompt
    """

    CHILD_COLLECTION  = "dnd_children"
    PARENT_COLLECTION = "dnd_parents"

    def __init__(self, persist_dir: str | None = None, embedding_function=None):
        if persist_dir:
            self.client = chromadb.PersistentClient(
                path=persist_dir,
                settings=Settings(anonymized_telemetry=False),
            )
        else:
            self.client = chromadb.EphemeralClient(
                settings=Settings(anonymized_telemetry=False),
            )

        kwargs = {"embedding_function": embedding_function} if embedding_function else {}

        self.children_col = self.client.get_or_create_collection(
            name=self.CHILD_COLLECTION,
            metadata={"hnsw:space": "cosine"},
            **kwargs,
        )
        self.parents_col = self.client.get_or_create_collection(
            name=self.PARENT_COLLECTION,
            metadata={"hnsw:space": "cosine"},
            **kwargs,
        )

    # ── Ingestion ──────────────────────────────────────────────────────────────

    def ingest(
        self,
        parents: list[ParentChunk],
        children: list[ChildChunk],
        batch_size: int = 200,
    ) -> dict[str, int]:
        """Upsert parents and children into their collections."""
        child_count = 0
        total = (len(children) + batch_size - 1) // batch_size
        for i in range(0, len(children), batch_size):
            batch = children[i : i + batch_size]
            n = i // batch_size + 1
            if n % 10 == 0 or n == total:
                print(f"  Children batch {n}/{total}", end="\r")
            self.children_col.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[
                    {
                        "parent_id": c.parent_id,
                        "parent_header": c.parent_header,
                        "content_type": c.content_type,
                        "tokens": c.tokens,
                        "position": c.position,
                    }
                    for c in batch
                ],
            )
            child_count += len(batch)
        print(f"  Children: {child_count:,} ingested")

        parent_count = 0
        total = (len(parents) + batch_size - 1) // batch_size
        for i in range(0, len(parents), batch_size):
            batch = parents[i : i + batch_size]
            n = i // batch_size + 1
            if n % 10 == 0 or n == total:
                print(f"  Parents batch {n}/{total}", end="\r")
            self.parents_col.upsert(
                ids=[p.id for p in batch],
                documents=[p.text for p in batch],
                metadatas=[
                    {
                        "header": p.header,
                        "tokens": p.tokens,
                        "child_count": len(p.child_ids),
                    }
                    for p in batch
                ],
            )
            parent_count += len(batch)
        print(f"  Parents:  {parent_count:,} ingested")

        return {"parents": parent_count, "children": child_count}

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        content_type_filter: str | None = None,
        content_type_boost: str | None = None,
        boost_factor: float = 2.0,
        expand_parents: bool = True,
    ) -> list[dict]:
        """
        Search children by similarity.

        content_type_filter : hard filter — ONLY return this type
        content_type_boost  : soft boost — retrieve 3x, re-rank, trim
        expand_parents      : fetch parent section for each result
        """
        where_filter = {"content_type": content_type_filter} if content_type_filter else None
        fetch_k = top_k * 3 if content_type_boost else top_k

        raw = self.children_col.query(
            query_texts=[query_text],
            n_results=fetch_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        if not raw["ids"] or not raw["ids"][0]:
            return []

        results = []
        for idx in range(len(raw["ids"][0])):
            meta     = raw["metadatas"][0][idx]
            distance = raw["distances"][0][idx]
            similarity = 1.0 - (distance / 2.0)  # cosine distance → similarity

            results.append({
                "child_id":      raw["ids"][0][idx],
                "text":          raw["documents"][0][idx],
                "content_type":  meta["content_type"],
                "parent_id":     meta["parent_id"],
                "parent_header": meta["parent_header"],
                "tokens":        meta["tokens"],
                "position":      meta["position"],
                "similarity":    round(similarity, 4),
            })

        if content_type_boost:
            for r in results:
                if r["content_type"] == content_type_boost:
                    r["similarity"] *= boost_factor
            results.sort(key=lambda x: x["similarity"], reverse=True)

        results = results[:top_k]

        if expand_parents:
            parent_ids = list({r["parent_id"] for r in results})
            parent_map = self._fetch_parents(parent_ids)
            for r in results:
                parent = parent_map.get(r["parent_id"])
                r["parent_text"]   = parent["text"]   if parent else None
                r["parent_tokens"] = parent["tokens"] if parent else None

        return results

    def _fetch_parents(self, parent_ids: list[str]) -> dict[str, dict]:
        if not parent_ids:
            return {}
        raw = self.parents_col.get(ids=parent_ids, include=["documents", "metadatas"])
        return {
            pid: {
                "text":   raw["documents"][i],
                "tokens": raw["metadatas"][i]["tokens"],
                "header": raw["metadatas"][i]["header"],
            }
            for i, pid in enumerate(raw["ids"])
        }

    # ── Context builder ────────────────────────────────────────────────────────

    def build_context(
        self,
        query_text: str,
        top_k: int = 5,
        max_context_tokens: int = 3000,
        content_type_boost: str | None = None,
        use_parents: bool = False,
    ) -> str:
        """
        Query → token-budgeted context string ready to inject into an LLM prompt.

        use_parents=False → focused child text (default)
        use_parents=True  → full section text (broader context)
        """
        results = self.query(
            query_text=query_text, top_k=top_k,
            content_type_boost=content_type_boost, expand_parents=True,
        )

        context_parts: list[str] = []
        running_tokens = 0

        for r in results:
            text   = r["parent_text"]   if use_parents and r["parent_text"]   else r["text"]
            tokens = r["parent_tokens"] if use_parents and r["parent_tokens"] else r["tokens"]

            if running_tokens + tokens > max_context_tokens:
                # Fall back to child if parent is too big
                if use_parents and r["tokens"] + running_tokens <= max_context_tokens:
                    text   = r["text"]
                    tokens = r["tokens"]
                else:
                    continue

            source_tag = f"[{r['content_type'].upper()}] {r['parent_header']}"
            context_parts.append(f"---\nSource: {source_tag}\n{text}")
            running_tokens += tokens

        return "\n\n".join(context_parts)

    def stats(self) -> dict:
        return {
            "children": self.children_col.count(),
            "parents":  self.parents_col.count(),
        }
