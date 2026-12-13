"""
Standardized MCP Client Bridge for LangGraph Agents.
Connects to isolated MCP servers via JSON-RPC 2.0 over stdio.
"""

import asyncio
import json
import os
import sys
from typing import Any, Dict, List

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Base directory containing all MCP server scripts
MCP_SERVERS_DIR = os.path.dirname(os.path.abspath(__file__))

def _extract_text_content(result: Any) -> str:
    """
    Extracts readable text/JSON string from an MCP CallToolResult payload.
    MCP returns a list of Content blocks (e.g., TextContent).
    """
    if not getattr(result, "content", None):
        return ""

    parts: List[str] = []
    for item in result.content:
        if hasattr(item, "text") and item.text is not None:
            parts.append(item.text)
        else:
            parts.append(str(item))
    return "\n".join(parts)

async def _call_mcp_tool_async(
    server_script: str,
    tool_name: str,
    arguments: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Spawns the target MCP server over stdio, performs protocol handshake,
    invokes the requested tool, and shuts down cleanly.
    """

    server_path = os.path.join(MCP_SERVERS_DIR, server_script)
    if not os.path.exists(server_path):
        raise FileNotFoundError(f"MCP server script not found: {server_path}")

    # Launch the server using the exact active virtual environment interpreter
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[server_path],
        env=os.environ.copy(),
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            # 1. Mandatory MCP JSON-RPC initialization handshake
            await session.initialize()

            # 2. Invoke the tool by name with JSON arguments
            result = await session.call_tool(tool_name, arguments or {})
            raw_text = _extract_text_content(result)

            # 3. Parse JSON responses automatically when possible
            try:
                parsed = json.loads(raw_text)
            except (json.JSONDecodeError, TypeError):
                parsed = raw_text

            return {
                "is_error": bool(getattr(result, "isError", False)),
                "raw": raw_text,
                "data": parsed,
            }

async def _list_mcp_tools_async(server_script: str) -> List[Dict[str, str]]:
    """
    Queries an MCP server for all tools it exposes (tool discovery).
    """
    server_path = os.path.join(MCP_SERVERS_DIR, server_script)
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[server_path],
        env=os.environ.copy(),
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            response = await session.list_tools()
            return [
                {
                    "name": tool.name,
                    "description": tool.description or "",
                }
                for tool in response.tools
            ]

def call_mcp_tool(
    server_script: str,
    tool_name: str,
    arguments: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Synchronous wrapper for LangGraph nodes to invoke an MCP tool safely.
    """
    try:
        return asyncio.run(_call_mcp_tool_async(server_script, tool_name, arguments))
    except Exception as e:
        print(f"-> [MCP Client] Tool '{tool_name}' on '{server_script}' failed: {e}")
        return {
            "is_error": True,
            "raw": str(e),
            "data": {"error": str(e)},
        }


def list_mcp_tools(server_script: str) -> List[Dict[str, str]]:
    """
    Synchronous wrapper to discover available tools from an MCP server.
    """
    try:
        return asyncio.run(_list_mcp_tools_async(server_script))
    except Exception as e:
        print(f"-> [MCP Client] Tool discovery on '{server_script}' failed: {e}")
        return []



