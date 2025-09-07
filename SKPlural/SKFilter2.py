import os
import asyncio
import logging
from semantic_kernel.utils.logging import setup_logging
from plugins.datetime import DateTimePlugin
from plugins.location import LocationPlugin
from dotenv import load_dotenv
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion, OpenAIPromptExecutionSettings
from semantic_kernel.contents.chat_history import ChatHistory
from semantic_kernel.connectors.ai import FunctionChoiceBehavior

from semantic_kernel.filters import PromptRenderContext, FilterTypes
from typing import Awaitable, Callable
from semantic_kernel.functions import KernelArguments

async def prompt_redering_filter(context: PromptRenderContext, next):
    print("Before Rendering...")

    await next(context)

    print("After Rendering...")

    context.rendered_prompt = (
        f"Answer in 10 words or less {context.rendered_prompt or ''}"
    )

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

kernel = Kernel()
kernel.remove_all_services()

service_id = "chat-gpt"

openai_chat = OpenAIChatCompletion(
    api_key=openai_api_key,
    ai_model_id="gpt-3.5-turbo",
    service_id=service_id
)

kernel.add_service(openai_chat)
kernel.add_filter(FilterTypes.PROMPT_RENDERING, prompt_redering_filter)

settings = kernel.get_prompt_execution_settings_from_service_id(service_id=service_id)

chat_function = kernel.add_function(
    plugin_name="ChatBot",
    function_name="Chat",
    prompt="{{$chat_history}}{{$user_input}}",
    template_format="semantic-kernel",
    prompt_execution_settings=settings,
)

chat_history = ChatHistory()
chat_history.add_system_message(
    "You are a chat bot. Your name is MJBot. You mood is very grumpy."
)
chat_history.add_user_message("Hi there, who are you?")


async def chat() -> bool:
    user_input = input("User > ")

    if user_input == "exit":
        return False
    
    answer = await kernel.invoke(
            chat_function,
            KernelArguments(
                user_input=user_input,
                chat_history=chat_history,
            ),
    )

    chat_history.add_user_message(user_input)
    chat_history.add_assistant_message(str(answer))

    print(f"MJBot:> {answer}")
    return True

async def main() -> None:
    chatting = True

    while chatting:
        chatting = await chat()

if __name__ == "__main__":
    asyncio.run(main())
