from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from piper.download_voices import download_voice
from piper.voice import PiperVoice

WORKSPACE_ROOT = Path(__file__).resolve().parent
DEFAULT_VOICE_NAME = os.getenv("PIPER_VOICE_NAME", "en_US-lessac-medium")
DEFAULT_VOICE_DIR = WORKSPACE_ROOT / "voices"
DEFAULT_MCP_SERVER = WORKSPACE_ROOT / "mcp_server" / "agent_output_server.py"
DEFAULT_MCP_PYTHON = WORKSPACE_ROOT / ".venv" / "Scripts" / "python.exe"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Speak typed text or MCP-delivered text using Piper TTS."
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--text", help="Text to speak immediately.")
    source_group.add_argument(
        "--stdin",
        action="store_true",
        help="Read text to speak from standard input.",
    )
    source_group.add_argument(
        "--file",
        dest="text_file",
        help="Read UTF-8 text from a file and speak it.",
    )
    source_group.add_argument(
        "--mcp-latest",
        action="store_true",
        help="Fetch the latest speakable text payload from the MCP server and speak it.",
    )
    source_group.add_argument(
        "--mcp-watch",
        action="store_true",
        help="Wait for new speakable text from the MCP server and speak it.",
    )

    parser.add_argument(
        "--loop",
        action="store_true",
        help="Keep polling MCP and speak each new item as it arrives.",
    )
    parser.add_argument(
        "--mcp-server",
        default=str(DEFAULT_MCP_SERVER),
        help="Path to the MCP server script.",
    )
    parser.add_argument(
        "--mcp-python",
        default=str(DEFAULT_MCP_PYTHON),
        help="Python interpreter used to run the MCP server.",
    )
    parser.add_argument(
        "--mcp-latest-tool",
        default="latest_agent_output",
        help="Tool name to call for one-shot MCP fetches.",
    )
    parser.add_argument(
        "--mcp-watch-tool",
        default="watch_latest_agent_output",
        help="Tool name to call when waiting for new MCP text.",
    )
    parser.add_argument(
        "--mcp-timeout",
        type=int,
        default=30,
        help="Timeout in seconds for MCP watch mode.",
    )
    parser.add_argument(
        "--mcp-poll-ms",
        type=int,
        default=500,
        help="Polling interval in milliseconds for MCP watch mode.",
    )

    parser.add_argument(
        "--voice-name",
        default=DEFAULT_VOICE_NAME,
        help="Piper voice name to use for auto-download, e.g. en_US-lessac-medium.",
    )
    parser.add_argument(
        "--voice-dir",
        default=str(DEFAULT_VOICE_DIR),
        help="Directory that stores Piper voice files.",
    )
    parser.add_argument("--model-path", help="Exact path to a Piper .onnx model file.")
    parser.add_argument(
        "--config-path",
        help="Exact path to the matching Piper .onnx.json config file.",
    )
    parser.add_argument(
        "--auto-download-voice",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically download the Piper voice if it is missing.",
    )
    parser.add_argument(
        "--save-wav",
        help="Optional WAV output path to keep the generated speech.",
    )
    parser.add_argument(
        "--no-play",
        action="store_true",
        help="Generate the WAV but do not play it over the speakers.",
    )

    args = parser.parse_args()
    if args.loop and not args.mcp_watch:
        parser.error("--loop requires --mcp-watch")

    return args


def resolve_voice_paths(args: argparse.Namespace) -> tuple[Path, Path, str]:
    if args.model_path:
        model_path = Path(args.model_path).expanduser()
        config_path = (
            Path(args.config_path).expanduser()
            if args.config_path
            else Path(f"{model_path}.json")
        )
        return model_path, config_path, model_path.stem

    voice_dir = Path(args.voice_dir).expanduser()
    model_path = voice_dir / f"{args.voice_name}.onnx"
    config_path = voice_dir / f"{args.voice_name}.onnx.json"
    return model_path, config_path, args.voice_name


def ensure_voice_files(
    model_path: Path,
    config_path: Path,
    voice_name: str,
    auto_download: bool,
) -> None:
    if model_path.exists() and config_path.exists():
        return

    if not auto_download:
        raise FileNotFoundError(
            f"Missing Piper voice files: {model_path} and/or {config_path}. "
            "Provide --model-path/--config-path or re-run with --auto-download-voice."
        )

    print(f"⬇️ Downloading Piper voice '{voice_name}' to {model_path.parent}...")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    download_voice(voice_name, model_path.parent)

    if not model_path.exists() or not config_path.exists():
        raise FileNotFoundError(
            f"Voice download did not produce the expected files: {model_path}, {config_path}"
        )


def load_voice(args: argparse.Namespace) -> PiperVoice:
    model_path, config_path, voice_name = resolve_voice_paths(args)
    ensure_voice_files(model_path, config_path, voice_name, args.auto_download_voice)
    print(f"🔈 Loading Piper voice from {model_path}...")
    return PiperVoice.load(model_path, config_path=config_path, use_cuda=False)


def extract_speakable_text(payload: Any) -> str:
    if isinstance(payload, str):
        return payload.strip()

    if isinstance(payload, dict):
        for key in (
            "speech_text",
            "output_text",
            "assistant_reply",
            "reply",
            "response",
            "message",
            "text",
            "full_text",
        ):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        for key in ("latest", "transcription", "result", "data", "item"):
            if key in payload:
                nested_text = extract_speakable_text(payload[key])
                if nested_text:
                    return nested_text

    if isinstance(payload, list):
        for item in payload:
            nested_text = extract_speakable_text(item)
            if nested_text:
                return nested_text

    return ""


def extract_session_id(payload: Any) -> str | None:
    if isinstance(payload, dict):
        for key in ("session_id", "output_id", "message_id", "id"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value

        latest = payload.get("latest")
        if isinstance(latest, dict):
            for key in ("session_id", "output_id", "message_id", "id"):
                value = latest.get(key)
                if isinstance(value, str) and value.strip():
                    return value

    return None


async def fetch_text_from_mcp(
    args: argparse.Namespace,
    *,
    watch: bool,
    after_record_id: str | None = None,
) -> tuple[str, str | None, str | None]:
    server = StdioServerParameters(
        command=str(Path(args.mcp_python).expanduser()),
        args=[str(Path(args.mcp_server).expanduser())],
        cwd=str(WORKSPACE_ROOT),
    )

    async with stdio_client(server) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            tool_name = args.mcp_watch_tool if watch else args.mcp_latest_tool
            tool_args = None
            if watch:
                tool_args = {
                    "timeout_seconds": args.mcp_timeout,
                    "poll_interval_ms": args.mcp_poll_ms,
                }
                if "agent_output" in tool_name or "output" in tool_name:
                    tool_args["after_output_id"] = after_record_id
                else:
                    tool_args["after_session_id"] = after_record_id

            result = await session.call_tool(tool_name, arguments=tool_args)
            payload = getattr(result, "structuredContent", None)
            if payload is None:
                payload = {}
                for content_item in getattr(result, "content", []) or []:
                    text = getattr(content_item, "text", "")
                    if not text:
                        continue
                    try:
                        payload = json.loads(text)
                    except json.JSONDecodeError:
                        payload = {"text": text}
                    break

    text = extract_speakable_text(payload)
    session_id = extract_session_id(payload)
    status = payload.get("status") if isinstance(payload, dict) else None
    return text, session_id, status


def synthesize_to_wav(voice: PiperVoice, text: str, wav_path: Path) -> Path:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return wav_path


def play_wav(wav_path: Path) -> None:
    with wave.open(str(wav_path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        frames = wav_file.readframes(wav_file.getnframes())

    audio = np.frombuffer(frames, dtype=np.int16)
    if channels > 1:
        audio = audio.reshape(-1, channels)

    sd.play(audio, sample_rate)
    sd.wait()


def speak_text(voice: PiperVoice, text: str, args: argparse.Namespace) -> Path:
    cleaned_text = " ".join(text.split())
    if not cleaned_text:
        raise ValueError("No speakable text was provided.")

    preview = cleaned_text if len(cleaned_text) <= 120 else cleaned_text[:117] + "..."
    print(f"🗣️ Speaking: {preview}")

    if args.save_wav:
        wav_path = Path(args.save_wav).expanduser()
    else:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            wav_path = Path(tmp_wav.name)

    synthesize_to_wav(voice, cleaned_text, wav_path)
    print(f"💾 WAV ready at {wav_path}")

    if not args.no_play:
        try:
            play_wav(wav_path)
            print("✅ Playback complete")
        except Exception as exc:
            print(f"⚠️ Playback failed: {exc}")
            print(f"   You can still open the WAV manually: {wav_path}")
    else:
        print("ℹ️ Playback skipped (--no-play)")

    return wav_path


def get_manual_text(args: argparse.Namespace) -> str:
    if args.text:
        return args.text.strip()
    if args.stdin:
        return sys.stdin.read().strip()
    if args.text_file:
        return Path(args.text_file).expanduser().read_text(encoding="utf-8").strip()
    return ""


def run_interactive_prompt(voice: PiperVoice, args: argparse.Namespace) -> None:
    print("Type text to speak. Submit a blank line to quit.")
    while True:
        text = input("\ntext> ").strip()
        if not text:
            print("👋 Exiting")
            return
        speak_text(voice, text, args)


def run_mcp_mode(voice: PiperVoice, args: argparse.Namespace) -> None:
    last_record_id: str | None = None

    while True:
        text, session_id, status = asyncio.run(
            fetch_text_from_mcp(
                args,
                watch=args.mcp_watch,
                after_record_id=last_record_id,
            )
        )

        if status == "timeout":
            print("⏳ No new MCP text arrived before the timeout.")
            if args.loop:
                continue
            return

        if not text:
            print("⚠️ The MCP response did not include any speakable text.")
            if args.loop:
                continue
            return

        speak_text(voice, text, args)
        if session_id:
            last_record_id = session_id

        if not args.loop:
            return


def main() -> None:
    args = parse_args()
    voice = load_voice(args)

    if args.mcp_latest or args.mcp_watch:
        run_mcp_mode(voice, args)
        return

    manual_text = get_manual_text(args)
    if manual_text:
        speak_text(voice, manual_text, args)
        return

    run_interactive_prompt(voice, args)


if __name__ == "__main__":
    main()