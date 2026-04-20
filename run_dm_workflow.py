from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib import error, request

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

WORKSPACE_ROOT = Path(__file__).resolve().parent
PYTHON_EXE = WORKSPACE_ROOT / ".venv" / "Scripts" / "python.exe"
AGENT_OUTPUT_SERVER = WORKSPACE_ROOT / "mcp_server" / "agent_output_server.py"
VOICE_ASSISTANT_SCRIPT = WORKSPACE_ROOT / "voice-assistant.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Minimal Dungeon Master workflow orchestrator. "
            "Calls RAG API, DiceMaster vision API, Gemini DM model, and an optional Gemini video API."
        )
    )
    parser.add_argument(
        "--player-input",
        default="",
        help="Player utterance text to send to the DM model.",
    )
    parser.add_argument(
        "--use-mic-input",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Capture and transcribe player input through mic_input.py when --player-input is not provided.",
    )
    parser.add_argument(
        "--mic-duration",
        type=int,
        default=5,
        help="Microphone recording duration in seconds.",
    )
    parser.add_argument(
        "--mic-model-name",
        default="small",
        help="Whisper model used by mic_input.py.",
    )
    parser.add_argument(
        "--mic-device",
        default="cpu",
        help="Inference device for mic_input.py.",
    )
    parser.add_argument(
        "--mic-compute-type",
        default="int8",
        help="Compute type for mic_input.py.",
    )
    parser.add_argument(
        "--mic-local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use only locally cached Whisper files.",
    )
    parser.add_argument(
        "--mic-audio-path",
        default=str(WORKSPACE_ROOT / "outputs" / "player_input.wav"),
        help="WAV output path for microphone capture.",
    )
    parser.add_argument(
        "--mic-jsonl-path",
        default=str(WORKSPACE_ROOT / "transcripts" / "audio_transcriptions.jsonl"),
        help="JSONL output path for mic transcription records.",
    )
    parser.add_argument(
        "--dice-image",
        default="",
        help="Path to a dice image captured from USB cam.",
    )
    parser.add_argument(
        "--capture-dice-image",
        action="store_true",
        help="Capture a dice image from USB cam using dicemaster.py.",
    )
    parser.add_argument(
        "--captured-dice-path",
        default=str(WORKSPACE_ROOT / "outputs" / "dice_snapshot.jpg"),
        help="Output path for captured USB cam image when --capture-dice-image is used.",
    )
    parser.add_argument(
        "--rag-url",
        default="http://localhost:8000/rag/query",
        help="RAG app HTTP endpoint.",
    )
    parser.add_argument(
        "--dicemaster-url",
        default="http://localhost:8001/dice/read",
        help="DiceMaster vision HTTP endpoint.",
    )
    parser.add_argument(
        "--gemini-api-key",
        default=os.environ.get("GEMINI_API_KEY", ""),
        help="Gemini API key (or set GEMINI_API_KEY env var).",
    )
    parser.add_argument(
        "--dm-model",
        default="gemini-2.0-flash",
        help="Gemini model for Dungeon Master text generation.",
    )
    parser.add_argument(
        "--video-model",
        default="gemini-2.0-flash",
        help="Gemini model for video generation request prompt build.",
    )
    parser.add_argument(
        "--video-url",
        default="",
        help=(
            "Optional video generation endpoint. "
            "If omitted, video generation is skipped."
        ),
    )
    parser.add_argument(
        "--publish-agent-output",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Publish DM text into local agent-output MCP feed.",
    )
    parser.add_argument(
        "--speak-output",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Speak Dungeon Master text through voice-assistant.py.",
    )
    parser.add_argument(
        "--voice-no-play",
        action="store_true",
        help="Forward --no-play to voice-assistant.py.",
    )
    parser.add_argument(
        "--voice-save-wav",
        default="",
        help="Optional WAV path forwarded to voice-assistant.py.",
    )
    return parser.parse_args()


def _post_json(url: str, payload: dict[str, Any], timeout: int = 60) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url=url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"Failed to call {url}: {exc.reason}") from exc


def fetch_rag_context(rag_url: str, player_input: str) -> str:
    response = _post_json(rag_url, {"query": player_input})
    context = response.get("context") or response.get("answer") or ""
    return str(context).strip()


def read_dice_result(dicemaster_url: str, image_path: Path) -> dict[str, Any]:
    if not image_path.exists():
        raise FileNotFoundError(f"Dice image not found: {image_path}")

    image_bytes = image_path.read_bytes()
    payload = {
        "image_b64": base64.b64encode(image_bytes).decode("ascii"),
        "image_name": image_path.name,
    }
    return _post_json(dicemaster_url, payload)


def resolve_dice_image_path(args: argparse.Namespace) -> Path:
    if args.capture_dice_image:
        from dicemaster import capture_single_frame

        captured_path = capture_single_frame(output_path=args.captured_dice_path)
        return Path(captured_path).resolve()

    if not args.dice_image:
        raise ValueError("Provide --dice-image or use --capture-dice-image.")

    return Path(args.dice_image).expanduser().resolve()


def resolve_player_input(args: argparse.Namespace) -> str:
    manual_text = args.player_input.strip()
    if manual_text:
        return manual_text

    if not args.use_mic_input:
        raise ValueError("Provide --player-input or enable --use-mic-input.")

    from mic_input import MicWhisperRecorder, WhisperRecorderConfig

    recorder = MicWhisperRecorder(
        WhisperRecorderConfig(
            duration=args.mic_duration,
            model_name=args.mic_model_name,
            device=args.mic_device,
            compute_type=args.mic_compute_type,
            local_files_only=args.mic_local_files_only,
            audio_path=Path(args.mic_audio_path),
            jsonl_path=Path(args.mic_jsonl_path),
        )
    )
    record = recorder.run()
    transcript = record.get("transcription", {}).get("full_text", "").strip()
    if not transcript:
        raise RuntimeError("No speech detected from mic_input.py recording.")
    return transcript


def call_gemini_dm(
    api_key: str,
    model: str,
    player_input: str,
    rag_context: str,
    dice_result: dict[str, Any],
) -> str:
    if not api_key:
        raise ValueError("Gemini API key is required. Set --gemini-api-key or GEMINI_API_KEY.")

    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        f"?key={api_key}"
    )

    prompt = (
        "You are a Dungeon Master. Keep responses cinematic but concise.\n\n"
        f"Player input: {player_input}\n"
        f"RAG rules/context: {rag_context or 'No RAG context provided.'}\n"
        f"Dice result JSON: {json.dumps(dice_result, ensure_ascii=False)}\n\n"
        "Return only the DM narration text."
    )

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ]
    }
    response = _post_json(endpoint, payload, timeout=90)

    candidates = response.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {json.dumps(response)}")

    parts = candidates[0].get("content", {}).get("parts", [])
    text_parts = [part.get("text", "") for part in parts if isinstance(part, dict)]
    dm_text = "\n".join(part for part in text_parts if part).strip()
    if not dm_text:
        raise RuntimeError(f"Gemini response did not include text: {json.dumps(response)}")
    return dm_text


def call_video_generation(
    video_url: str,
    api_key: str,
    video_model: str,
    dm_text: str,
    dice_result: dict[str, Any],
) -> dict[str, Any] | None:
    if not video_url:
        return None

    payload = {
        "api_key": api_key,
        "model": video_model,
        "prompt": (
            "Create a short cinematic recap of this DnD round. "
            f"Narration: {dm_text}. Dice: {json.dumps(dice_result, ensure_ascii=False)}"
        ),
    }
    return _post_json(video_url, payload, timeout=120)


async def publish_agent_output(text: str, source_agent: str = "gemini-dungeonmaster") -> dict[str, Any]:
    server = StdioServerParameters(
        command=str(PYTHON_EXE),
        args=[str(AGENT_OUTPUT_SERVER)],
        cwd=str(WORKSPACE_ROOT),
    )

    async with stdio_client(server) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(
                "publish_agent_output",
                arguments={
                    "text": text,
                    "source_agent": source_agent,
                    "priority": "normal",
                    "audience": "human-user",
                },
            )
            return result.structuredContent or {}


def speak_with_voice_assistant(text: str, args: argparse.Namespace) -> None:
    if not PYTHON_EXE.exists():
        raise FileNotFoundError(f"Python executable not found: {PYTHON_EXE}")
    if not VOICE_ASSISTANT_SCRIPT.exists():
        raise FileNotFoundError(f"voice-assistant.py not found: {VOICE_ASSISTANT_SCRIPT}")

    command = [
        str(PYTHON_EXE),
        str(VOICE_ASSISTANT_SCRIPT),
        "--text",
        text,
    ]
    if args.voice_no_play:
        command.append("--no-play")
    if args.voice_save_wav:
        command.extend(["--save-wav", args.voice_save_wav])

    completed = subprocess.run(command, cwd=WORKSPACE_ROOT)
    if completed.returncode != 0:
        raise RuntimeError(f"voice-assistant.py failed with exit code {completed.returncode}")


def main() -> None:
    args = parse_args()
    player_input = resolve_player_input(args)
    dice_image_path = resolve_dice_image_path(args)
    print(f"Using player input: {player_input}")
    print(f"Using dice image: {dice_image_path}")

    print("[1/6] Querying RAG app...")
    rag_context = fetch_rag_context(args.rag_url, player_input)

    print("[2/6] Reading dice result from DiceMaster...")
    dice_result = read_dice_result(args.dicemaster_url, dice_image_path)

    print("[3/6] Generating Dungeon Master response with Gemini...")
    dm_text = call_gemini_dm(
        api_key=args.gemini_api_key,
        model=args.dm_model,
        player_input=player_input,
        rag_context=rag_context,
        dice_result=dice_result,
    )

    published_record: dict[str, Any] | None = None
    if args.publish_agent_output:
        print("[4/6] Publishing DM response to agent-output feed...")
        published_record = asyncio.run(publish_agent_output(dm_text))
    else:
        print("[4/6] Skipping agent-output publish (disabled).")

    if args.speak_output:
        print("[5/6] Speaking Dungeon Master output via voice-assistant.py...")
        speak_with_voice_assistant(dm_text, args)
    else:
        print("[5/6] Skipping voice output (disabled).")

    print("[6/6] Requesting video generation...")
    video_result = call_video_generation(
        video_url=args.video_url,
        api_key=args.gemini_api_key,
        video_model=args.video_model,
        dm_text=dm_text,
        dice_result=dice_result,
    )

    print("\n=== WORKFLOW RESULT ===")
    print(f"DM text: {dm_text}")
    print(f"RAG context chars: {len(rag_context)}")
    print(f"Dice result: {json.dumps(dice_result, ensure_ascii=False)}")
    if published_record:
        output_id = (published_record.get("record") or {}).get("output_id")
        print(f"Agent output published: {output_id}")
    else:
        print("Agent output published: skipped")

    if video_result is None:
        print("Video generation: skipped (--video-url not set)")
    else:
        print(f"Video generation response: {json.dumps(video_result, ensure_ascii=False)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Workflow failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
