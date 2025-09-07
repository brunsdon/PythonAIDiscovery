import os
import asyncio
from dotenv import load_dotenv
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion, OpenAITextEmbedding
from semantic_kernel.memory import SemanticTextMemory, VolatileMemoryStore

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

async def main():

    memory = SemanticTextMemory(
        storage=VolatileMemoryStore(),
        embeddings_generator=embedding_service,
    )

    await memory.save_information(
        collection="travel_notes",
        id="note1",
        text="User is currently in Barcelona.",
    )

    await memory.save_information(
        collection="travel_notes",
        id="note2",
        text="User enjoys modern art museums and seaside walks.",
    )

    await memory.save_information(
        collection="travel_notes",
        id="note3",
        text="Today is Saturday and the user is free in the afternoon.",
    )

    query = "What should I recommend for this afternoon?"

    results = await memory.search(collection="travel_notes", query=query, limit=3)

    if not results:
        print("No relevant memory round.")
        return
    
    context_info = results[0].text
    prompt_with_context = f"Based on this context: '{context_info}', what can I suggest to do this afternoon?"

    response_with_context = await kernel.invoke_prompt(prompt_with_context)

    print(response_with_context)

if __name__ == "__main__":
    asyncio.run(main())
