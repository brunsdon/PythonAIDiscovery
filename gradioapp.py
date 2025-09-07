import gradio as gr
import os
import asyncio
from dotenv import load_dotenv
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")

kernel = Kernel()
kernel.remove_all_services()
service = OpenAIChatCompletion(
    service_id="default",
    api_key=openai_api_key,
    ai_model_id="gpt-3.5-turbo",
)

kernel.add_service(service)

# Your existing function
async def reply(user_text: str) -> str:

    result = await kernel.invoke_prompt(user_text)

    return str(result)  # demo

# If your function is stateless, this is all you need:
demo = gr.ChatInterface(
    fn=lambda message, history: asyncio.run(reply(message)),
    title="Local Chat",
    description="Type a message and I'll respond using my Python script."
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)  # LAN-accessible
