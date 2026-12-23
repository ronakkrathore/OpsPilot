import asyncio

from opspilot.llm.groq_provider import GroqProvider


async def main():
    provider = GroqProvider()

    response = await provider.generate(
        "Return exactly this SQL query and nothing else: SELECT 1;"
    )

    print("Groq API response:")
    print(response)


if __name__ == "__main__":
    asyncio.run(main())