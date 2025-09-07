import asyncio
import os
from dotenv import load_dotenv

from semantic_kernel import Kernel
from semantic_kernel.agents import Agent, ChatCompletionAgent, ConcurrentOrchestration
from semantic_kernel.agents.runtime import InProcessRuntime
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")

def get_agents(pKernel: Kernel) -> list[Agent]:
    """Return a list of agents that will participate in the concurrent orchestration.

    Feel free to add or remove agents.
    """
    physics_agent = ChatCompletionAgent(
        name="PhysicsExpert",
        instructions="You are an expert in physics. You answer questions from a physics perspective.",
        kernel=pKernel,
    )
    chemistry_agent = ChatCompletionAgent(
        name="ChemistryExpert",
        instructions="You are an expert in chemistry. You answer questions from a chemistry perspective.",
        kernel=pKernel,
    )
    shakespear_agent = ChatCompletionAgent(
        name="ShakespeareExpert",
        instructions="You are an expert in Shakespeare's works. You answer questions from a Shakespearean perspective.",
        kernel=pKernel,
    )
    sex_addict_agent = ChatCompletionAgent(
        name="SexAddictExpert",
        instructions="You are an expert in sexual addiction. You answer questions from a sexual addiction perspective.",
        kernel=pKernel,
    )

    return [physics_agent, chemistry_agent, shakespear_agent, sex_addict_agent]

async def main():
    kernel = Kernel()
    kernel.remove_all_services()
    service = OpenAIChatCompletion(
        service_id="default",
        api_key=openai_api_key,
        ai_model_id="gpt-3.5-turbo",
    )
    
    kernel.add_service(service)

    agents = get_agents(kernel)
    orchestration = ConcurrentOrchestration(members=agents)

    runtime = InProcessRuntime()
    runtime.start()

    orchestration_result = await orchestration.invoke(
        task="What is temperature?",
        runtime=runtime
    ) 


    value = await orchestration_result.get(timeout=20)
    for item in value:
        print(f"# {item.name}: {item.content}")

    await runtime.stop_when_idle()

if __name__ == "__main__":
    asyncio.run(main())