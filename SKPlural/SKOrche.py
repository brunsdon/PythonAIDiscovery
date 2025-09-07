import os
import asyncio
import logging
from semantic_kernel.utils.logging import setup_logging
from plugins.datetime import DateTimePlugin
from plugins.location import LocationPlugin
from dotenv import load_dotenv
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion, OpenAIPromptExecutionSettings

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

async def main():
    setup_logging()
    logging.getLogger("semantic_kernel").setLevel(logging.DEBUG)
    logging.getLogger("kernel").setLevel(logging.DEBUG)

    kernel = Kernel()
    kernel.remove_all_services()
    openai_chat = OpenAIChatCompletion(
        service_id="default",
        api_key=openai_api_key,
        ai_model_id="gpt-3.5-turbo",
    )

    kernel.add_service(openai_chat)

    kernel.add_plugin(LocationPlugin(), plugin_name="location_plugin")
    kernel.add_plugin(DateTimePlugin(), plugin_name="date_time_plugin")

    semantic_functions = kernel.add_plugin(parent_directory=".", plugin_name="prompts")
    trip_function = semantic_functions["trip"]

    response = await kernel.invoke(function=trip_function)
    print(response)

if __name__ == "__main__":
    asyncio.run(main())
