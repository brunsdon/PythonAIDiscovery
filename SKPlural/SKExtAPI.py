import os
import asyncio
from plugins.location import LocationPlugin
from dotenv import load_dotenv
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion, OpenAIPromptExecutionSettings
from semantic_kernel.contents.chat_history import ChatHistory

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

    kernel.add_plugin(LocationPlugin(), plugin_name="location_plugin")

    excecution_settings = OpenAIPromptExecutionSettings()

    location_function = kernel.get_function(
        plugin_name="location_plugin", function_name="GetLocationInfo"
    )
    location_info = await kernel.invoke(location_function)

    history = ChatHistory()

    history.add_system_message("User location: " + str(location_info))

    userInput = None

    while True:
        userInput = input("User > ")

        if userInput == "exit":
            break

        history.add_user_message(userInput)

        result = await openai_chat.get_chat_message_content(
            chat_history=history,
            settings=excecution_settings,
        )

        print("Assistant > " + str(result))

        history.add_message(result)



if __name__ == "__main__":
    asyncio.run(main())
