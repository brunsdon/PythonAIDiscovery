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

from semantic_kernel.filters import FunctionInvocationContext, FilterTypes
from typing import Awaitable, Callable

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

async def logger_filter(
        context: FunctionInvocationContext,
        next: Callable[[FunctionInvocationContext], Awaitable[None]],
) -> None:
    print(f"Before: {context.function.plugin_name}.{context.function.name}")
    await next(context)
    print(f"After: {context.function.plugin_name}.{context.function.name}")

async def main():
    # setup_logging()
    # logging.getLogger("semantic_kernel").setLevel(logging.DEBUG)
    # logging.getLogger("kernel").setLevel(logging.DEBUG)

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
    kernel.add_filter(FilterTypes.FUNCTION_INVOCATION, logger_filter)

    excecution_settings = OpenAIPromptExecutionSettings(
        function_choice_behavior=FunctionChoiceBehavior.Auto(
            auto_invoke=True,
            filters={
                "included_plugins": [
                    "date_time_plugin",
                    "location_plugin",
                ]
            }
        )
    )

    history = ChatHistory()
    history.add_system_message(
        "You are a travel againt expert, be camp and polite. Only give advide about trips. If there is anything else asked respond with I don't know."
    )

    userInput = None

    while True:
        userInput = input("User > ")

        if userInput == "exit":
            break

        history.add_user_message(userInput)

        result = await openai_chat.get_chat_message_content(
            chat_history=history,
            settings=excecution_settings,
            kernel=kernel
        )

        print("Assistant > " + str(result))

        history.add_message(result)

if __name__ == "__main__":
    asyncio.run(main())
