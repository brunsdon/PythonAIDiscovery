import os
import asyncio
from dotenv import load_dotenv
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion, OpenAIPromptExecutionSettings
from semantic_kernel.prompt_template import InputVariable, PromptTemplateConfig
from plugins.datetime import DateTimePlugin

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

    semantic_functions = kernel.add_plugin(parent_directory=".", plugin_name="prompts")

    activities_function = semantic_functions["activities"]

    time_plugin = kernel.add_plugin(DateTimePlugin(), plugin_name="date_time_plugin")

    get_current_time = time_plugin["GetTime"]
    current_time = await get_current_time(kernel)

    response = await kernel.invoke(function=activities_function, city="Melbourne", time=current_time)
    print("Assistant > ", response)

if __name__ == "__main__":
    asyncio.run(main())
