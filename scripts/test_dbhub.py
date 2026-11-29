
import asyncio
import os
import shutil
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    # Check required configuration
    password = os.environ.get("ANALYST_DB_PASSWORD")

    if not password:
        raise RuntimeError("ANALYST_DB_PASSWORD is not set")

    # Locate DBHub executable
    dbhub_path = shutil.which("dbhub")

    if not dbhub_path:
        raise RuntimeError("DBHub executable not found in PATH")

    # Locate project configuration
    config_path = Path(__file__).resolve().parents[1] / "dbhub.toml"

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration not found: {config_path}")

    # Configure DBHub subprocess
    server_params = StdioServerParameters(
        command=dbhub_path,
        args=["--config", str(config_path), "--transport", "stdio"],
        env={
            "ANALYST_DB_PASSWORD": password
        }
    )

    print("Starting DBHub MCP connection...")

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:

            # Initialize MCP session
            await session.initialize()

            print("\nMCP connection established!")

            # Discover available tools
            result = await session.list_tools()

            print("\nAvailable MCP tools:")

            for tool in result.tools:
                print(f"\n- {tool.name}")
                print(f"  Description: {tool.description}")

            # Execute a read-only SQL query through MCP
            print("\nTesting SQL execution...")

            query_result = await session.call_tool(
                "execute_sql",
                arguments={
                    "sql": """
                        SELECT
                            current_database() AS database_name,
                            current_user AS connected_user,
                            version() AS postgres_version;
                    """
                }
            )

            print("\nSQL Query Result:")

            for content in query_result.content:
                if hasattr(content, "text"):
                    print(content.text)

            if query_result.is_error:
                raise RuntimeError("SQL execution failed")

    print("\nDBHub MCP connection closed.")


if __name__ == "__main__":
    asyncio.run(main())
