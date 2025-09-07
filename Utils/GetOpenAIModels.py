import asyncio
from dotenv import load_dotenv
import os
import openai

load_dotenv()

async def main():

    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set.")
    print(openai_api_key)

    openai.api_type = "open_ai"
    openai.api_key = openai_api_key
    models = openai.models.list()
    for model in models.data:
        print(f"Model ID: {model.id}, Object: {model.object}")
        print(model)

if __name__ == "__main__":
    asyncio.run(main())