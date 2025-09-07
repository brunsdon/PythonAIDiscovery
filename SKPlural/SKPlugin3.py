import os
import asyncio
from dotenv import load_dotenv
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion, OpenAIPromptExecutionSettings
from semantic_kernel.prompt_template import InputVariable, PromptTemplateConfig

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

    execution_settings = OpenAIPromptExecutionSettings(
        max_tokens=2000,
        temperature=0.7,
    )

    prompt_template_config = PromptTemplateConfig(
        template=prompt,
        name="travel",
        template_format="semantic-kernel",
        input_variables=[
            InputVariable(name="city", description="The required city", is_required=True),
            InputVariable(name="time", description="Thre required time", is_required=True),
        ],
        execution_settings=execution_settings,
    )

    travel_function = kernel.add_function(
        function_name="travelFunc",
        plugin_name="travelPlugin",
        prompt_template_config=prompt_template_config,
    )
    
    response = await kernel.invoke(function=travel_function, city="Melbourne", time="11am")
    print("Assistant > ", response)

if __name__ == "__main__":
    asyncio.run(main())
