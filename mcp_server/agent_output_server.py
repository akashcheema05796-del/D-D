from __future__ import annotations

import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
AGENT_OUTPUT_PATH = WORKSPACE_ROOT / "agent_outputs" / "agent_outputs.jsonl"
SCHEMA_PATH = WORKSPACE_ROOT / "schemas" / "agent_output.schema.json"

mcp = FastMCP(
    "agent-output-feed",
    instructions=(
        "Expose agent-produced speech text as JSON Lines for a speaker or UI consumer. "
        "Use publish_agent_output to enqueue a message, latest_agent_output to read the newest one, "
        "and watch_latest_agent_output to wait for newly published output."
    ),
)


def _load_records() -> list[dict[str, Any]]:
    if not AGENT_OUTPUT_PATH.exists():
        return []

    records: list[dict[str, Any]] = []
    with AGENT_OUTPUT_PATH.open("r", encoding="utf-8") as output_file:
        for line_number, line in enumerate(output_file, start=1):
            payload = line.strip()
            if not payload:
                continue

            try:
                records.append(json.loads(payload))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at line {line_number} in {AGENT_OUTPUT_PATH}: {exc}"
                ) from exc

    return records


def _append_record(record: dict[str, Any]) -> None:
    AGENT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with AGENT_OUTPUT_PATH.open("a", encoding="utf-8") as output_file:
        output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


@mcp.tool(description="Publish agent text to the JSONL output queue for speech playback.")
def publish_agent_output(
    text: str,
    source_agent: str = "downstream-agent",
    priority: str = "normal",
    audience: str = "human-user",
) -> dict[str, Any]:
    cleaned_text = " ".join(text.split())
    if not cleaned_text:
        raise ValueError("text must not be empty")

    record = {
        "schema_version": "1.0.0",
        "record_type": "agent_output",
        "output_id": str(uuid.uuid4()),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_agent": source_agent,
        "priority": priority,
        "audience": audience,
        "text": cleaned_text,
        "delivery": {
            "channel": "speaker",
            "status": "ready",
        },
        "metadata": {
            "input_format": "jsonl",
            "consumer": "voice-assistant.py",
        },
    }
    _append_record(record)
    return {
        "status": "queued",
        "source_file": str(AGENT_OUTPUT_PATH),
        "record": record,
    }


@mcp.tool(description="Return the most recent agent output record.")
def latest_agent_output() -> dict[str, Any]:
    records = _load_records()
    return {
        "source_file": str(AGENT_OUTPUT_PATH),
        "record_count": len(records),
        "latest": records[-1] if records else None,
    }


@mcp.tool(description="List recent agent output records, newest first.")
def list_agent_outputs(limit: int = 5) -> dict[str, Any]:
    if limit < 1:
        raise ValueError("limit must be >= 1")

    records = _load_records()
    items = list(reversed(records[-limit:]))
    return {
        "source_file": str(AGENT_OUTPUT_PATH),
        "record_count": len(records),
        "items": items,
    }


@mcp.tool(description="Search recent agent outputs for matching text.")
def search_agent_outputs(query: str, limit: int = 5) -> dict[str, Any]:
    cleaned_query = query.strip().lower()
    if not cleaned_query:
        raise ValueError("query must not be empty")
    if limit < 1:
        raise ValueError("limit must be >= 1")

    matches: list[dict[str, Any]] = []
    for record in reversed(_load_records()):
        text = record.get("text", "")
        if isinstance(text, str) and cleaned_query in text.lower():
            matches.append(record)
        if len(matches) >= limit:
            break

    return {
        "query": query,
        "match_count": len(matches),
        "items": matches,
    }


@mcp.tool(description="Return the JSON schema used by the agent-output feed.")
def get_agent_output_schema() -> dict[str, Any]:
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
        "Poll the JSONL agent-output feed for a new record. "
        "Use after_output_id to wait for something newer than the last item you processed."
    )
)
def watch_latest_agent_output(
    after_output_id: str | None = None,
    timeout_seconds: int = 30,
    poll_interval_ms: int = 500,
) -> dict[str, Any]:
    if timeout_seconds < 1:
        raise ValueError("timeout_seconds must be >= 1")
    if poll_interval_ms < 100:
        raise ValueError("poll_interval_ms must be >= 100")

    deadline = time.time() + timeout_seconds

    while time.time() <= deadline:
        latest = latest_agent_output()
        record = latest["latest"]
        if record is not None:
            output_id = record.get("output_id")
            if after_output_id is None or output_id != after_output_id:
                return {
                    "status": "updated",
                    "source_file": latest["source_file"],
                    "record_count": latest["record_count"],
                    "latest": record,
                }

        time.sleep(poll_interval_ms / 1000)

    return {
        "status": "timeout",
        "source_file": str(AGENT_OUTPUT_PATH),
        "record_count": len(_load_records()),
        "latest": latest_agent_output()["latest"],
        "after_output_id": after_output_id,
    }


@mcp.resource(
    "agent-output://latest",
    name="Latest agent output",
    description="The latest agent output record as formatted JSON.",
    mime_type="application/json",
)
def latest_agent_output_resource() -> str:
    latest = latest_agent_output()["latest"]
    return json.dumps(latest or {}, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    print(f"Starting MCP server for {AGENT_OUTPUT_PATH}", file=sys.stderr)
    mcp.run(transport="stdio")
