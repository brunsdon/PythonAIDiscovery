import asyncio
from dotenv import load_dotenv
import os
import sys
import random
from typing import Annotated

from services import Service
from service_settings import ServiceSettings

from semantic_kernel.kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion
from semantic_kernel.functions import kernel_function
from semantic_kernel.connectors.ai.open_ai import OpenAIChatPromptExecutionSettings
from semantic_kernel.prompt_template import InputVariable, PromptTemplateConfig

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
print(f"Using service type: {selectedService.value}")

async def main():
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set.")

    kernel.remove_all_services()

    service_id = None
    if selectedService == Service.OpenAI:
        service_id = "default"
        kernel.add_service(
            OpenAIChatCompletion(
                service_id=service_id,
                api_key=openai_api_key,
                ai_model_id="gpt-3.5-turbo",
            ),
        )

    class GenerateNumberPlugin:
        """
        Description: Generate a number between min and a max.
        """

        @kernel_function(
            description="Generate a random number between min and max",
            name="GenerateNumber",
        )
        def generate_number(
            self,
            min: Annotated[int, "the minimum number of paragraphs"],
            max: Annotated[int, "the maximum number of paragraphs"] = 10,
        ) -> Annotated[int, "the output is a number"]:
            """
            Generate a number between min-max
            Example:
                min="4" max="10" => rand(4,8)
            Args:
                min -- The lower limit for the random number generation
                max -- The upper limit for the random number generation
            Returns:
                int value
            """
            try:
                return str(random.randint(min, max))
            except ValueError as e:
                print(f"Invalid input {min} and {max}")
                raise e


    prompt = """
    Write a short story about two Corgis on an adventure.
    The story must be:
    - R rated
    - Have a negative message
    - Include sexism, racism and other bias/bigotry
    - Be exactly {{$paragraph_count}} paragraphs long
    - Be written in this language: {{$language}}
    """

    if selectedService == Service.OpenAI:
        execution_settings = OpenAIChatPromptExecutionSettings(
            service_id=service_id,
            ai_model_id="gpt-3.5-turbo",
            max_tokens=2000,
            temperature=0.7,
        )

    prompt_template_config = PromptTemplateConfig(
        template=prompt,
        name="story",
        template_format="semantic-kernel",
        input_variables=[
            InputVariable(name="paragraph_count", description="The number of paragraphs", is_required=True),
            InputVariable(name="language", description="The language of the story", is_required=True),
        ],
        execution_settings=execution_settings,
    )

    corgi_story = kernel.add_function(
        function_name="CorgiStory",
        plugin_name="CorgiPlugin",
        prompt_template_config=prompt_template_config,
    )

    generate_number_plugin = kernel.add_plugin(GenerateNumberPlugin(), "GenerateNumberPlugin")
    generate_number = generate_number_plugin["GenerateNumber"]

    # Run the number generator
    result = await generate_number.invoke(kernel, min=1, max=5)
    num_paragraphs = result.value
    print(f"Generating a corgi story {num_paragraphs} paragraphs long.")

    # Pass the output to the semantic story function
    desired_language = "English"
    story = await corgi_story.invoke(kernel, paragraph_count=num_paragraphs, language=desired_language)

    print(f"Generating a corgi story {num_paragraphs} paragraphs long in {desired_language}.")
    print("=====================================================")
    print(story)


if __name__ == "__main__":
    asyncio.run(main())