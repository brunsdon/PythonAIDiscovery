import asyncio
from dotenv import load_dotenv
import os
import sys
import openai

from semantic_kernel import __version__
from semantic_kernel.kernel import Kernel

from services import Service
from service_settings import ServiceSettings

load_dotenv()
kernel = Kernel()

notebook_dir = os.path.abspath("")
parent_dir = os.path.dirname(notebook_dir)
grandparent_dir = os.path.dirname(parent_dir)

sys.path.append(grandparent_dir)

service_settings = ServiceSettings()

selectedService = (
    Service.OpenAI
    if service_settings.global_llm_service is None
    else Service(service_settings.global_llm_service.lower())
)

async def main():
    print("Running the main function asynchronously.")
    await asyncio.sleep(2)
    
    print(f"Semantic Kernel version: {__version__}")
    await asyncio.sleep(2)
    print("Finished running the main function.")

    print(notebook_dir)
    print(f"Using service type: {selectedService}")

    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set.")
    #print(openai_api_key)

    openai.api_type = "open_ai"
    openai.api_key = openai_api_key
    models = openai.models.list()
    #for model in models.data:
        #print(f"Model ID: {model.id}, Object: {model.object}")

    kernel.remove_all_services()

    service_id = None
    if selectedService == Service.OpenAI:
        from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion

        service_id = "default"
        kernel.add_service(
            OpenAIChatCompletion(
                service_id=service_id,
                api_key=openai_api_key,
                ai_model_id="gpt-4o",
            ),
        )
    elif selectedService == Service.AzureOpenAI:
        from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion

        service_id = "default"
        kernel.add_service(
            AzureChatCompletion(
                service_id=service_id,
            ),
        )
    
    plugin = kernel.add_plugin(parent_directory="./prompt_template_samples/", plugin_name="FunPlugin")

    from semantic_kernel.functions import KernelArguments

    joke_function = plugin["Joke"]

    joke = await kernel.invoke(
        joke_function,
        KernelArguments(input="time travel to dinosaur age", style="super silly"),
    )
    print(joke)

if __name__ == "__main__":
    asyncio.run(main())