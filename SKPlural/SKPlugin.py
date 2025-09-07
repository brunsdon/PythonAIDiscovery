import os
import asyncio
from dotenv import load_dotenv
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

async def main():
    kernel = Kernel()
    kernel.remove_all_services()
    openai_chat = OpenAIChatCompletion(
        service_id="default",
        api_key=openai_api_key,
        ai_model_id="gpt-3.5-turbo",
    )

    kernel.add_service(openai_chat)

    prompt = "What can I do in {{$city}} at the moment {{$time}}"
    
    response = await kernel.invoke_prompt(prompt=prompt, city="Melbourne", time="morning")
    print("Assistant > ", response)

if __name__ == "__main__":
    asyncio.run(main())
