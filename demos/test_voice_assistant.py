from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

WORKSPACE_ROOT = Path(__file__).resolve().parent
DEFAULT_MCP_SERVER = WORKSPACE_ROOT / "mcp_server" / "agent_output_server.py"
DEFAULT_MCP_PYTHON = WORKSPACE_ROOT / ".venv" / "Scripts" / "python.exe"
DEFAULT_TEXT = "I am your Dungeon Master. Prepare to start the campaign."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publish a test message to the dedicated agent-output MCP server."
    )
    parser.add_argument(
        "--text",
        default=DEFAULT_TEXT,
        help="Text to enqueue for the voice assistant.",
    )
    parser.add_argument(
        "--source-agent",
        default="voice-assistant-test",
        help="Source agent label stored in the MCP record.",
    )
    parser.add_argument(
        "--priority",
        default="high",
        help="Priority label for the queued output.",
    )
    parser.add_argument(
        "--audience",
        default="human-user",
        help="Audience label for the queued output.",
    )
    parser.add_argument(
        "--mcp-server",
        default=str(DEFAULT_MCP_SERVER),
        help="Path to the agent-output MCP server script.",
    )
    parser.add_argument(
        "--mcp-python",
        default=str(DEFAULT_MCP_PYTHON),
        help="Python interpreter used to run the MCP server.",
    )
    return parser.parse_args()


async def publish_message(args: argparse.Namespace) -> dict[str, object]:
    server = StdioServerParameters(
        command=str(Path(args.mcp_python).expanduser()),
        args=[str(Path(args.mcp_server).expanduser())],
        cwd=str(WORKSPACE_ROOT),
    )

    async with stdio_client(server) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(
                "publish_agent_output",
                {
                    "text": args.text,
                    "source_agent": args.source_agent,
                    "priority": args.priority,
                    "audience": args.audience,
                },
            )
            return result.structuredContent or {}


def main() -> None:
    args = parse_args()
    result = asyncio.run(publish_message(args))
    record = result.get("record", {})
    if not isinstance(record, dict):
        raise RuntimeError(f"Unexpected MCP response: {result}")

    print("✅ Published test voice message")
    print(f"output_id: {record.get('output_id')}")
    print(f"text: {record.get('text')}")
    print(f"jsonl: {result.get('source_file')}")


if __name__ == "__main__":
    main()
