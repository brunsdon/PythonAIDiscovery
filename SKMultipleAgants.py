import asyncio
import os
from dataclasses import dataclass
from typing import List

from semantic_kernel import Kernel
from semantic_kernel.contents import ChatHistory, AuthorRole, ChatMessageContent, TextContent
from semantic_kernel.connectors.ai.open_ai import OpenAIChatCompletion, OpenAIChatPromptExecutionSettings
from semantic_kernel.connectors.ai.chat_completion_client_base import ChatCompletionClientBase

# ---------- Agent definition ----------
@dataclass
class Agent:
    name: str
    system_prompt: str
    kernel: Kernel
    chat: ChatHistory
    svc: ChatCompletionClientBase

    async def respond(self, messages: List[ChatMessageContent], max_tokens: int = 600) -> ChatMessageContent:
        """Append incoming messages into this agent's chat history and ask the LLM to respond."""
        for m in messages:
            # mirror only the latest external content into this agent's view
            if m.role != AuthorRole.SYSTEM:
                self.chat.add_message(ChatMessageContent(
                    role=m.role,
                    items=[TextContent(text=f"[{m.role.value}] {m.content}")]
                ))
        # always ensure the system prompt is present at the start
        if not any(msg.role == AuthorRole.SYSTEM for msg in self.chat.messages):
            self.chat.add_system_message(self.system_prompt)

        settings = OpenAIChatPromptExecutionSettings(max_tokens=max_tokens, temperature=0.2)
        reply: ChatMessageContent = await self.svc.get_chat_message_content(self.chat, settings=settings)
        # store reply locally for context
        self.chat.add_message(ChatMessageContent(
            role=reply.role,
            items=[TextContent(text=f"[{reply.role.value}] {reply.content}")]
        ))
        # tag with agent name for the orchestrator
        return ChatMessageContent(role=AuthorRole.ASSISTANT, content=f"[{self.name}] {reply.content}")

def make_agent(name: str, system_prompt: str, model_id: str) -> Agent:
    kernel = Kernel()
    svc = OpenAIChatCompletion(ai_model_id=model_id, api_key=os.environ.get("OPENAI_API_KEY"))
    kernel.add_service(svc)
    chat = ChatHistory()
    chat.add_system_message(system_prompt)
    return Agent(name=name, system_prompt=system_prompt, kernel=kernel, chat=chat, svc=svc)

# ---------- Orchestrator ----------
async def multi_agent_run(user_task: str):
    model_id = "gpt-4o-mini"  # or your Azure/OpenAI deployment name

    moderator = make_agent(
        "Moderator",
        "You coordinate experts. Decide the next best agent to speak and what they should do. "
        "Keep the conversation moving toward delivering a final, actionable answer for the user. "
        "When the solution is ready, produce a concise FINAL answer.",
        model_id
    )

    analyst = make_agent(
        "Analyst",
        "You are a data analyst specializing in business intelligence and data visualization. "
        "You extract insights from data and present them clearly.",
        model_id
    )

    architect = make_agent(
        "Architect",
        "You are a senior solutions architect for Azure AI (RAG, AI Search, OpenAI, Functions, Eventing). "
        "You produce clear designs, choices, and trade-offs.",
        model_id
    )

    coder = make_agent(
        "Coder",
        "You write runnable Python and shell scripts. Be precise and practical. "
        "Prefer Semantic Kernel Python examples.",
        model_id
    )

    tester = make_agent(
        "Tester",
        "You write and execute tests for software applications. Ensure quality and reliability.",
        model_id
    )

    agents = {"Analyst": analyst, "Architect": architect, "Coder": coder, "Tester": tester}
    transcript: List[ChatMessageContent] = []

    # Seed conversation with the user's request
    transcript.append(ChatMessageContent(role=AuthorRole.USER, content=user_task))

    # Run a small round-robin directed by the Moderator (bounded for safety)
    for _ in range(6):
        # Ask moderator who should speak next and why, given the transcript
        mod_prompt = ChatMessageContent(
            role=AuthorRole.USER,
            content=(
                "Given the conversation so far, choose one of: Analyst, Architect, Coder, Tester, or Finish.\n"
                "When making a choice consider that each agent must be used at least once.\n"
                "Reply in JSON with keys: next, instruction.\n"
                "If enough information exists, set next='Finish' and summarize FINAL answer."
                f"\n\nConversation:\n{''.join([m.content for m in transcript])}"
            )
        )
        mod_reply = await moderator.respond([mod_prompt])
        transcript.append(mod_reply)

        # Cheap parse (model is instructed to return JSON)
        txt = mod_reply.content
        #print(f"Moderator's prompt: {mod_prompt.content}")
        #print(f"Moderator's decision: {txt}")
        next_agent = "Finish"
        instruction = ""
        import json, re
        try:
            blob = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
            next_agent = blob.get("next", "Finish")
            instruction = blob.get("instruction", "")
        except Exception:
            # fall back: if can't parse, assume finish
            next_agent = "Finish"

        if next_agent == "Finish":
            break

        # Route to chosen agent
        agent = agents[next_agent]
        routed_user_msg = ChatMessageContent(role=AuthorRole.USER, content=instruction)
        agent_reply = await agent.respond([routed_user_msg])
        transcript.append(agent_reply)
        #print(f"Agent {agent.name} replied: {agent_reply.content}")

    # Ask moderator for final user-facing answer (last turn)
    final_prompt = ChatMessageContent(
        role=AuthorRole.USER,
        content="Compose the FINAL answer for the user now. Be concise and actionable."
    )
    final_reply = await moderator.respond([final_prompt])
    return final_reply.content

# ---------- Example ----------
if __name__ == "__main__":
    print(asyncio.run(multi_agent_run(
        "Design a small Azure RAG chatbot POC using Semantic Kernel (Python) and OpenAI. "
        "Return: (1) architecture, (2) minimal code outline, (3) how to run locally, (4) testing strategy."
    )))
