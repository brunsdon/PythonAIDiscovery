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
    ChatBot can have a conversation with you about any topic.
    It can give explicit instructions or say 'I don't know' if it does not have an answer.

    {{$history}}
    User: {{$user_input}}
    ChatBot: """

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
        name="chat",
        template_format="semantic-kernel",
        input_variables=[
            InputVariable(name="user_input", description="The user input", is_required=True),
            InputVariable(name="history", description="The conversation history", is_required=True),
        ],
        execution_settings=execution_settings,
    )

    chat_function = kernel.add_function(
        function_name="chat",
        plugin_name="chatPlugin",
        prompt_template_config=prompt_template_config,
    )

    from semantic_kernel.contents import ChatHistory

    chat_history = ChatHistory()
    chat_history.add_system_message("You are a helpful chatbot who is good about giving book recommendations.")

    from semantic_kernel.functions import KernelArguments

    arguments = KernelArguments(user_input="Hi, I'm looking for book suggestions", history=chat_history)

    response = await kernel.invoke(chat_function, arguments)
    print(response)

    chat_history.add_assistant_message(str(response))

    async def chat(input_text: str) -> None:
        # Save new message in the context variables
        print(f"User: {input_text}")

        # Process the user message and get an answer
        answer = await kernel.invoke(chat_function, KernelArguments(user_input=input_text, history=chat_history))

        # Show the response
        print(f"ChatBot: {answer}")

        chat_history.add_user_message(input_text)
        chat_history.add_assistant_message(str(answer))

    await chat("I love history and philosophy, I'd like to learn something new about Greece, any suggestion?")

    await chat("that sounds interesting, what is it about?")

    await chat("if I read that book, what exactly will I learn about Greek history?")

    await chat("could you list some more books I could read about this topic?")

    print(chat_history)

if __name__ == "__main__":
    asyncio.run(main())