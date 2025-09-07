import os
import asyncio
from dotenv import load_dotenv
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion, OpenAITextEmbedding

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

kernel = Kernel()
kernel.remove_all_services()

chat_service = OpenAIChatCompletion(
    api_key=openai_api_key,
    ai_model_id="gpt-3.5-turbo",
)

embedding_service = OpenAITextEmbedding(
    api_key=openai_api_key,
    ai_model_id="text-embedding-ada-002",
)

kernel.add_service(chat_service)
kernel.add_service(embedding_service)

TEXTS = [
    "It's nice to relax on a hot summers day.",
    "When it's hot I like to relax outside.",
]

async def main():
    text_embedded = await embedding_service.generate_embeddings(TEXTS)

    print("Embeddings for similar texts:\n", text_embedded)

    print("\n--- ? LLM Response WITH/WITHOUT Memory ---")

if __name__ == "__main__":
    asyncio.run(main())
