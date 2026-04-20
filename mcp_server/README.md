# Audio Transcription MCP Server

This minimal MCP server exposes the JSONL feed written by `mic_whisper.py`.

## Tools
- `latest_transcription` — return the newest JSONL record
- `list_transcriptions(limit=5)` — return recent records
- `search_transcriptions(query, limit=5)` — find matching transcript text
- `watch_latest_transcription(after_session_id=None, timeout_seconds=30, poll_interval_ms=500)` — poll for a newer record
- `get_schema` — return the JSON schema for the record format

## Resource
- `transcript://latest` — latest record as formatted JSON

## Run manually

```powershell
.\.venv\Scripts\python.exe .\mcp_server\transcription_feed_server.py
```

## VS Code MCP config

The workspace includes `.vscode/mcp.json` so the server can be wired into MCP-aware tooling.

## Downstream agent contract

See `mcp_server/AGENT_CONTRACT.md` for the recommended prompt and handoff contract for another agent consuming this feed.
