"""MCP (Model Context Protocol) server exposing Vestige as spatial memory for agents.

Run with ``vestige-mcp`` (stdio transport).  Requires the ``mcp`` extra
(``pip install "mcp>=1.2,<2"``).  See ``docs/MCP_SERVER.md`` for the full
tool reference and Claude Desktop / Claude Code configuration.
"""

from vestige.mcp.server import build_server, get_client, main, reset_client

__all__ = [
    "build_server",
    "get_client",
    "main",
    "reset_client",
]
