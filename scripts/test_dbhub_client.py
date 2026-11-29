
import asyncio
import json

from opspilot.tools.dbhub_client import DBHubClient


async def main():
    client = DBHubClient()

    try:
        print("Connecting to DBHub...")

        await client.connect()
        print("MCP connection established!")

        print("\nDiscovering available tools...")

        tools = await client.list_tools()

        for tool in tools:
            print(f"\nTool: {tool['name']}")
            print(f"Description: {tool['description']}")

        print("\nTesting SQL execution...")

        result = await client.execute_sql(
            """
            SELECT
                current_database() AS database_name,
                current_user AS connected_user,
                version() AS postgres_version;
            """
        )

        print("\nSQL Result:")
        print(json.dumps(result, indent=2))

        if not result["success"]:
            raise RuntimeError("SQL execution failed")

        print("\nDBHub client test passed!")

    finally:
        await client.disconnect()
        print("\nDBHub connection closed.")


if __name__ == "__main__":
    asyncio.run(main())
