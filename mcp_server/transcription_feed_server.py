from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT_PATH = WORKSPACE_ROOT / "transcripts" / "audio_transcriptions.jsonl"
SCHEMA_PATH = WORKSPACE_ROOT / "schemas" / "audio_transcription.schema.json"

mcp = FastMCP(
    "audio-transcription-feed",
    instructions=(
        "Expose microphone transcription records stored as JSON Lines for downstream agents. "
        "Use latest_transcription for the newest item, list_transcriptions for recent history, "
        "search_transcriptions to find matching utterances, and get_schema to inspect the payload shape."
    ),
)


def _load_records() -> list[dict[str, Any]]:
    if not TRANSCRIPT_PATH.exists():
        return []

    records: list[dict[str, Any]] = []
    with TRANSCRIPT_PATH.open("r", encoding="utf-8") as transcript_file:
        for line_number, line in enumerate(transcript_file, start=1):
            payload = line.strip()
            if not payload:
                continue

            try:
                records.append(json.loads(payload))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at line {line_number} in {TRANSCRIPT_PATH}: {exc}"
                ) from exc

    return records


@mcp.tool(description="Return the latest transcription record from the JSONL feed.")
def latest_transcription() -> dict[str, Any]:
    records = _load_records()
    return {
        "source_file": str(TRANSCRIPT_PATH),
        "record_count": len(records),
        "latest": records[-1] if records else None,
    }


@mcp.tool(description="List recent transcription records, newest first.")
def list_transcriptions(limit: int = 5) -> dict[str, Any]:
    if limit < 1:
        raise ValueError("limit must be >= 1")

    records = _load_records()
    items = list(reversed(records[-limit:]))
    return {
        "source_file": str(TRANSCRIPT_PATH),
        "record_count": len(records),
        "items": items,
    }


@mcp.tool(description="Search transcriptions for matching text.")
def search_transcriptions(query: str, limit: int = 5) -> dict[str, Any]:
    cleaned_query = query.strip().lower()
    if not cleaned_query:
        raise ValueError("query must not be empty")
    if limit < 1:
        raise ValueError("limit must be >= 1")

    matches: list[dict[str, Any]] = []
    for record in reversed(_load_records()):
        transcription = record.get("transcription", {})
        full_text = transcription.get("full_text", "")
        segment_text = " ".join(
            segment.get("text", "") for segment in transcription.get("segments", [])
        )

        haystacks = [full_text, segment_text]
        if any(cleaned_query in text.lower() for text in haystacks if isinstance(text, str)):
            matches.append(record)

        if len(matches) >= limit:
            break

    return {
        "query": query,
        "match_count": len(matches),
        "items": matches,
    }


@mcp.tool(description="Return the JSON schema used by the transcription feed.")
def get_schema() -> dict[str, Any]:
    if not SCHEMA_PATH.exists():
        return {
            "exists": False,
            "path": str(SCHEMA_PATH),
        }

    return {
        "exists": True,
        "path": str(SCHEMA_PATH),
        "schema": json.loads(SCHEMA_PATH.read_text(encoding="utf-8")),
    }


@mcp.tool(
    description=(
        "Poll the JSONL feed for a new transcription record. "
        "Use after_session_id to wait for something newer than the last item you processed."
    )
)
def watch_latest_transcription(
    after_session_id: str | None = None,
    timeout_seconds: int = 30,
    poll_interval_ms: int = 500,
) -> dict[str, Any]:
    if timeout_seconds < 1:
        raise ValueError("timeout_seconds must be >= 1")
    if poll_interval_ms < 100:
        raise ValueError("poll_interval_ms must be >= 100")

    deadline = time.time() + timeout_seconds
    last_seen_id = after_session_id

    while time.time() <= deadline:
        latest = latest_transcription()
        record = latest["latest"]
        if record is not None:
            session_id = record.get("session_id")
            if last_seen_id is None or session_id != last_seen_id:
                return {
                    "status": "updated",
                    "source_file": latest["source_file"],
                    "record_count": latest["record_count"],
                    "latest": record,
                }

        time.sleep(poll_interval_ms / 1000)

    return {
        "status": "timeout",
        "source_file": str(TRANSCRIPT_PATH),
        "record_count": len(_load_records()),
        "latest": latest_transcription()["latest"],
        "after_session_id": after_session_id,
    }


@mcp.resource(
    "transcript://latest",
    name="Latest transcript",
    description="The latest transcription record as formatted JSON.",
    mime_type="application/json",
)
def latest_transcript_resource() -> str:
    latest = latest_transcription()["latest"]
    return json.dumps(latest or {}, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    print(f"Starting MCP server for {TRANSCRIPT_PATH}", file=sys.stderr)
    mcp.run(transport="stdio")
