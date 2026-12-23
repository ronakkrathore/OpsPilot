
import asyncio
import json

from opspilot.tools.dbhub_client import DBHubClient
from opspilot.analyst.schema_inspector import SchemaInspector


async def main():
    client = DBHubClient()

    try:
        await client.connect()

        inspector = SchemaInspector(client)

        schema = await inspector.get_schema()

        print("\nComplete Business Schema:")
        print(json.dumps(schema, indent=4, default=str))

        print("\nDiscovered tables:")
        for table_name in schema["tables"]:
            print(f"- {table_name}")

    finally:
        await client.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
