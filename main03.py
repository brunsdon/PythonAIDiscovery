import asyncio
from dotenv import load_dotenv
import os
import sys
import openai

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
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set.")

    kernel.remove_all_services()

    service_id = None

    if selectedService == Service.OpenAI:
        from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion

        service_id = "default"
        kernel.add_service(
            OpenAIChatCompletion(
                service_id=service_id,
                api_key=openai_api_key,
                ai_model_id="gpt-3.5-turbo",
            ),
        )
    

    from semantic_kernel.connectors.ai.open_ai import AzureChatPromptExecutionSettings, OpenAIChatPromptExecutionSettings
    from semantic_kernel.prompt_template import InputVariable, PromptTemplateConfig
    
    prompt = """
    {{$input}}

    Give me the TLDR in 5 words or less.
    """

    text = """
        1) A robot may not injure a human being or, through inaction,
        allow a human being to come to harm.

        2) A robot must obey orders given it by human beings except where
        such orders would conflict with the First Law.

        3) A robot must protect its own existence as long as such protection
        does not conflict with the First or Second Law.
    """

    if selectedService == Service.OpenAI:
        execution_settings = OpenAIChatPromptExecutionSettings(
            service_id=service_id,
            ai_model_id="gpt-3.5-turbo",
            max_tokens=2000,
            temperature=0.7,
        )
    elif selectedService == Service.AzureOpenAI:
        execution_settings = AzureChatPromptExecutionSettings(
            service_id=service_id,
            ai_model_id="gpt-35-turbo",
            max_tokens=2000,
            temperature=0.7,
        )

    prompt_template_config = PromptTemplateConfig(
        template=prompt,
        name="tldr",
        template_format="semantic-kernel",
        input_variables=[
            InputVariable(name="input", description="The user input", is_required=True),
        ],
        execution_settings=execution_settings,
    )

    tldr_function = kernel.add_function(
        function_name="tldrFunction",
        plugin_name="tldrPlugin",
        prompt_template_config=prompt_template_config,
    )

    summary = await kernel.invoke(tldr_function, input=text)

    print(f"Output: {summary}")







if __name__ == "__main__":
    asyncio.run(main())