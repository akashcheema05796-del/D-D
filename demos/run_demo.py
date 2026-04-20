from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent
PYTHON_EXE = WORKSPACE_ROOT / ".venv" / "Scripts" / "python.exe"
TEST_SCRIPT = WORKSPACE_ROOT / "test_voice_assistant.py"
VOICE_ASSISTANT_SCRIPT = WORKSPACE_ROOT / "voice-assistant.py"
DEFAULT_TEXT = "I am your Dungeon Master. Prepare to start the campaign."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the end-to-end COMMSMASTER demo: publish text to MCP and speak it."
    )
    parser.add_argument(
        "--text",
        default=DEFAULT_TEXT,
        help="Text to publish and then speak.",
    )
    parser.add_argument(
        "--source-agent",
        default="run-demo",
        help="Source agent label attached to the published MCP message.",
    )
    parser.add_argument(
        "--no-play",
        action="store_true",
        help="Generate the WAV through voice-assistant.py but skip speaker playback.",
    )
    parser.add_argument(
        "--save-wav",
        help="Optional WAV output path passed through to voice-assistant.py.",
    )
    return parser.parse_args()


def run_command(command: list[str], description: str) -> None:
    print(f"\n▶ {description}")
    print("$", " ".join(shlex.quote(part) for part in command))
    completed = subprocess.run(command, cwd=WORKSPACE_ROOT)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main() -> None:
    if not PYTHON_EXE.exists():
        raise FileNotFoundError(f"Python executable not found: {PYTHON_EXE}")

    args = parse_args()

    publish_cmd = [
        str(PYTHON_EXE),
        str(TEST_SCRIPT),
        "--text",
        args.text,
        "--source-agent",
        args.source_agent,
    ]
    run_command(publish_cmd, "Publishing demo text to the agent-output MCP server")

    speak_cmd = [str(PYTHON_EXE), str(VOICE_ASSISTANT_SCRIPT), "--mcp-latest"]
    if args.no_play:
        speak_cmd.append("--no-play")
    if args.save_wav:
        speak_cmd.extend(["--save-wav", args.save_wav])

    run_command(speak_cmd, "Speaking the latest agent output through Piper")
    print("\n✅ Demo complete")


if __name__ == "__main__":
    main()
