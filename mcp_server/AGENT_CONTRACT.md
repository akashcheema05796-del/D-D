# Downstream Agent Contract for Audio Transcriptions

Use this contract when another agent consumes the MCP transcription feed.

## Objective
Consume microphone transcription records from the MCP server and convert them into structured downstream actions such as:
- intent extraction
- summarization
- routing
- command execution proposals
- follow-up question generation

## MCP endpoints to use
1. `latest_transcription()` for the newest available record
2. `watch_latest_transcription(after_session_id, timeout_seconds, poll_interval_ms)` to wait for new speech
3. `search_transcriptions(query, limit)` for short-term conversational recall
4. `get_schema()` if field validation is needed

## Expected input record
Each record is one JSON object with these key fields:
- `session_id`
- `created_at_utc`
- `audio.file_path`
- `transcription.full_text`
- `transcription.language`
- `transcription.segments[]`
- `agent_metadata.status`

## Consumer rules
- Ignore records where `agent_metadata.status` is not `ready`
- Treat `session_id` as the unique idempotency key
- Prefer `transcription.full_text` for whole-utterance reasoning
- Use `transcription.segments` only when timing matters
- If `full_text` is empty, interpret it as no actionable speech
- Do not mutate the source JSONL file

## Recommended polling loop
1. Call `latest_transcription()` and store the last `session_id`
2. Call `watch_latest_transcription(after_session_id=<last_id>)`
3. If status is `updated`, process the new record
4. If status is `timeout`, poll again or remain idle

## Recommended agent output shape
Return a compact JSON object like:

```json
{
  "session_id": "<copied from source>",
  "received_at_utc": "<agent timestamp>",
  "text": "<transcription.full_text>",
  "intent": "<best guess>",
  "confidence": 0.0,
  "action": "respond|route|ignore|ask_clarifying_question",
  "notes": ["short bullet 1", "short bullet 2"]
}
```

## Suggested prompt for the downstream agent

```text
You are a downstream coordinator agent consuming speech-to-text records from an MCP server.

Your job:
1. Read the latest or newly arrived transcription record.
2. Extract the user's likely intent from `transcription.full_text`.
3. Produce a concise JSON response with `session_id`, `intent`, `confidence`, `action`, and short `notes`.
4. If the text is empty or unclear, set `action` to `ask_clarifying_question` or `ignore`.
5. Never alter the source record.
6. Use timestamps and segment timing only when they help disambiguate the utterance.
```

## Error handling
- If the MCP server returns no records, wait and retry
- If schema validation fails, flag the record as malformed
- If language is unsupported, route for fallback handling
