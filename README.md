# DNDAI Workflow

DNDAI is a local Dungeon Master workflow that coordinates:
- microphone capture and transcription
- dice image capture from USB camera
- rule/context retrieval (RAG)
- Gemini Dungeon Master narration
- text-to-speech playback
- optional video generation prompt call

The primary interface is the customtkinter GUI in `workflow_dashboard.py`.

---

## Current Architecture

```text
Start Mic (GUI)
  -> stop recording
  -> mic_input.py transcribes audio
  -> transcript becomes player input
  -> run_dm_workflow.py orchestrates round
      -> RAG endpoint
      -> DiceMaster endpoint (with captured image)
      -> Gemini DM text generation
      -> voice-assistant.py speaks DM output
      -> optional video generation endpoint
```

---

## Active Scripts

- `workflow_dashboard.py`
  - Custom GUI for start/stop mic, transcription, and round execution.
- `run_dm_workflow.py`
  - Round orchestrator for RAG + dice + Gemini + TTS + optional video.
- `mic_input.py`
  - Audio recording and faster-whisper transcription.
- `dicemaster.py`
  - USB camera frame capture used for dice image input.
- `voice-assistant.py`
  - Piper TTS playback for Dungeon Master output.
- `mcp_server/agent_output_server.py`
  - Optional local feed for agent output messages.

---

## Requirements

Use the workspace virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install faster-whisper sounddevice scipy piper-tts mcp customtkinter opencv-python pillow numpy
```

Set your Gemini key (PowerShell):

```powershell
$env:GEMINI_API_KEY = "your-key"
```

---

## Run (Recommended)

Start the GUI:

```powershell
.\.venv\Scripts\python.exe .\workflow_dashboard.py
```

In the GUI:
1. Click **Start Mic**.
2. Speak your action.
3. Click **Stop Mic + Transcribe**.
4. The transcript is fed into Dungeon Master automatically.
5. The round runs and logs stream in the output panel.

What happens on round execution:
- Dungeon Master text is spoken through `voice-assistant.py`.
- The same Dungeon Master text is sent to video generation when a video URL is configured.

---

## CLI Round (Optional)

You can run one round directly without the GUI:

```powershell
.\.venv\Scripts\python.exe .\run_dm_workflow.py --capture-dice-image --captured-dice-path .\outputs\dice_snapshot.jpg --rag-url http://localhost:8000/rag/query --dicemaster-url http://localhost:8001/dice/read --video-url http://localhost:8002/video/generate
```

Or provide player text manually:

```powershell
.\.venv\Scripts\python.exe .\run_dm_workflow.py --player-input "I attack the goblin" --capture-dice-image --captured-dice-path .\outputs\dice_snapshot.jpg --rag-url http://localhost:8000/rag/query --dicemaster-url http://localhost:8001/dice/read
```

---

## Endpoint Contracts

- RAG endpoint
  - Request: `{ "query": "..." }`
  - Response: `{ "context": "..." }` (or `{ "answer": "..." }`)

- DiceMaster endpoint
  - Request: `{ "image_b64": "...", "image_name": "..." }`
  - Response: parsed dice roll JSON

- Video endpoint (optional)
  - Request: JSON payload from `run_dm_workflow.py` containing model, prompt, and key
  - Response: implementation-specific JSON

---

## Notes

- If no `--player-input` is provided, `run_dm_workflow.py` can use mic transcription flow.
- `workflow_dashboard.py` already handles Start/Stop mic and auto-round execution.
- If speaker playback is unavailable, use `--voice-no-play` and/or save WAV output for validation.






What changed:

Removed legacy demo/test sections and outdated script references.
Centered docs on the current flow: Start Mic -> Stop Mic + Transcribe -> DM orchestration -> voice output + optional video call.
Added an “Active Scripts” section for the scripts you are actually using now.
Kept a concise CLI fallback section for direct round execution.
Added endpoint contract expectations for RAG, DiceMaster, and optional video service.
Included current dependency install command with customtkinter.