import os
import shutil
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import json
from contextlib import AsyncExitStack

class DBHubClient:
    """Client for communicating with PostgreSQL through DBHub MCP."""

    def __init__(self) -> None:
        self.dbhub_path = shutil.which("dbhub")

        if not self.dbhub_path:
            raise RuntimeError("DBHub executable not found in PATH")

        self.password = os.environ.get("ANALYST_DB_PASSWORD")

        if not self.password:
            raise RuntimeError("ANALYST_DB_PASSWORD is not set")

        self.config_path = (
            Path(__file__).resolve().parents[3] / "dbhub.toml"
        )

        if not self.config_path.exists():
            raise FileNotFoundError(
                f"DBHub configuration not found: {self.config_path}"
            )

    async def connect(self) -> None:
        """Start DBHub and establish an MCP session."""

        self._exit_stack = AsyncExitStack()

        try:
            server_params = StdioServerParameters(
                command=self.dbhub_path,
                args=[
                    "--config",
                    str(self.config_path),
                    "--transport",
                    "stdio",
                ],
                env={
                    **os.environ,
                    "ANALYST_DB_PASSWORD": self.password,
                },
            )

            read_stream, write_stream = await self._exit_stack.enter_async_context(
                stdio_client(server_params)
            )

            self.session = await self._exit_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )

            await self.session.initialize()

        except BaseException:
            await self._exit_stack.aclose()
            raise

    async def disconnect(self) -> None:
        """Close MCP session and DBHub subprocess."""

        if hasattr(self, "_exit_stack"):
            await self._exit_stack.aclose()
            del self._exit_stack

        if hasattr(self, "session"):
            del self.session

    async def list_tools(self) -> list[dict[str, Any]]:
        """Return the tools exposed by DBHub."""

        if not hasattr(self, "session"):
            raise RuntimeError("MCP client is not connected")

        result = await self.session.list_tools()

        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in result.tools
        ]


    async def execute_sql(self, sql: str) -> dict[str, Any]:
        """Execute a read-only SQL query through DBHub."""

        if not hasattr(self, "session"):
            raise RuntimeError("MCP client is not connected")

        if not sql.strip():
            raise ValueError("SQL query cannot be empty")

        result = await self.session.call_tool(
            "execute_sql",
            arguments={"sql": sql},
        )

        if result.is_error:
            error_messages = [
                item.text
                for item in result.content
                if hasattr(item, "text")
            ]

            raise RuntimeError(
                "DBHub SQL execution failed: "
                + "\n".join(error_messages)
            )

        for item in result.content:
            if hasattr(item, "text"):
                try:
                    return json.loads(item.text)
                except json.JSONDecodeError:
                    raise RuntimeError(
                        f"DBHub returned non-JSON response: {item.text}"
                    )

        raise RuntimeError("DBHub returned an empty response")
