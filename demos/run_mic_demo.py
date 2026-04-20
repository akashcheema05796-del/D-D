from __future__ import annotations

import argparse
import asyncio
import shlex
import subprocess
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from mic_input import MicWhisperRecorder, WhisperRecorderConfig

WORKSPACE_ROOT = Path(__file__).resolve().parent
PYTHON_EXE = WORKSPACE_ROOT / ".venv" / "Scripts" / "python.exe"
VOICE_ASSISTANT_SCRIPT = WORKSPACE_ROOT / "voice-assistant.py"
TRANSCRIPTION_SERVER = WORKSPACE_ROOT / "mcp_server" / "transcription_feed_server.py"
AGENT_OUTPUT_SERVER = WORKSPACE_ROOT / "mcp_server" / "agent_output_server.py"


def parse_args() -> argparse.Namespace:
    defaults = WhisperRecorderConfig()
    parser = argparse.ArgumentParser(
        description=(
            "Run the live mic echo demo: record 5 seconds of audio, log the transcript, "
            "send it through the MCP flow, and speak it back through Piper."
        )
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=defaults.duration,
        help=f"Recording duration in seconds (default: {defaults.duration}).",
    )
    parser.add_argument(
        "--samplerate",
        type=int,
        default=defaults.samplerate,
        help=f"Sample rate in Hz (default: {defaults.samplerate}).",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=defaults.channels,
        help=f"Number of channels to record (default: {defaults.channels}).",
    )
    parser.add_argument(
        "--audio-dtype",
        default=defaults.audio_dtype,
        help=f"NumPy dtype for recording (default: {defaults.audio_dtype}).",
    )
    parser.add_argument(
        "--model-name",
        default=defaults.model_name,
        help=f"Whisper model name (default: {defaults.model_name}).",
    )
    parser.add_argument(
        "--device",
        default=defaults.device,
        help=f"Inference device (default: {defaults.device}).",
    )
    parser.add_argument(
        "--compute-type",
        default=defaults.compute_type,
        help=f"faster-whisper compute type (default: {defaults.compute_type}).",
    )
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=defaults.local_files_only,
        help=f"Use only cached Whisper files (default: {defaults.local_files_only}).",
    )
    parser.add_argument(
        "--audio-path",
        default=str(defaults.audio_path),
        help=f"WAV output path (default: {defaults.audio_path}).",
    )
    parser.add_argument(
        "--jsonl-path",
        default=str(defaults.jsonl_path),
        help=f"JSONL transcript path (default: {defaults.jsonl_path}).",
    )
    parser.add_argument(
        "--source-agent",
        default="mic-echo-demo",
        help="Source agent label used when publishing to the agent-output MCP feed.",
    )
    parser.add_argument(
        "--use-existing-audio",
        help="Optional path to an existing WAV file for non-microphone testing.",
    )
    parser.add_argument(
        "--no-play",
        action="store_true",
        help="Generate the echoed speech but skip speaker playback.",
    )
    parser.add_argument(
        "--save-wav",
        help="Optional WAV path forwarded to voice-assistant.py.",
    )
    return parser.parse_args()


def build_recorder(args: argparse.Namespace) -> MicWhisperRecorder:
    config = WhisperRecorderConfig(
        samplerate=args.samplerate,
        duration=args.duration,
        channels=args.channels,
        audio_dtype=args.audio_dtype,
        model_name=args.model_name,
        device=args.device,
        compute_type=args.compute_type,
        local_files_only=args.local_files_only,
        audio_path=Path(args.audio_path),
        jsonl_path=Path(args.jsonl_path),
    )
    return MicWhisperRecorder(config)


async def call_mcp_tool(
    server_script: Path,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    server = StdioServerParameters(
        command=str(PYTHON_EXE),
        args=[str(server_script)],
        cwd=str(WORKSPACE_ROOT),
    )

    async with stdio_client(server) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            return result.structuredContent or {}


def run_command(command: list[str], description: str) -> None:
    print(f"\n▶ {description}")
    print("$", " ".join(shlex.quote(part) for part in command))
    completed = subprocess.run(command, cwd=WORKSPACE_ROOT)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def record_and_log_transcription(args: argparse.Namespace) -> dict[str, Any]:
    recorder = build_recorder(args)

    if args.use_existing_audio:
        existing_audio = Path(args.use_existing_audio).expanduser()
        print(f"🎧 Using existing audio file instead of live mic: {existing_audio}")
        return recorder.process_audio_file(existing_audio, append_record=True)

    return recorder.run()


def main() -> None:
    if not PYTHON_EXE.exists():
        raise FileNotFoundError(f"Python executable not found: {PYTHON_EXE}")

    args = parse_args()
    record = record_and_log_transcription(args)
    full_text = record.get("transcription", {}).get("full_text", "")

    if not full_text:
        print("⚠️ No speech was detected, so nothing will be sent for playback.")
        return

    latest_transcription = asyncio.run(
        call_mcp_tool(TRANSCRIPTION_SERVER, "latest_transcription")
    )
    latest_text = (
        latest_transcription.get("latest", {})
        .get("transcription", {})
        .get("full_text", "")
    )
    print(f"🧾 Latest transcription via MCP: {latest_text}")

    published = asyncio.run(
        call_mcp_tool(
            AGENT_OUTPUT_SERVER,
            "publish_agent_output",
            {
                "text": latest_text,
                "source_agent": args.source_agent,
                "priority": "normal",
                "audience": "human-user",
            },
        )
    )
    output_id = published.get("record", {}).get("output_id")
    print(f"📨 Published echoed text to agent-output MCP feed (output_id={output_id})")

    speak_cmd = [str(PYTHON_EXE), str(VOICE_ASSISTANT_SCRIPT), "--mcp-latest"]
    if args.no_play:
        speak_cmd.append("--no-play")
    if args.save_wav:
        speak_cmd.extend(["--save-wav", args.save_wav])

    run_command(speak_cmd, "Speaking the latest echoed transcription via Piper")
    print("\n✅ Live mic demo complete")


if __name__ == "__main__":
    main()
