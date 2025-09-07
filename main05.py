import asyncio
from dotenv import load_dotenv
import os
import sys
import openai

from semantic_kernel.kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import (
    OpenAIChatCompletion,
    OpenAITextEmbedding,
)

from services import Service
from service_settings import ServiceSettings

from semantic_kernel.connectors.in_memory import InMemoryStore
from semantic_kernel.data.vector import VectorStoreField, vectorstoremodel
from semantic_kernel.data.vector import VectorSearchProtocol
from semantic_kernel.functions import KernelFunction
from semantic_kernel.prompt_template import PromptTemplateConfig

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

print(f"Selected service: {selectedService}")



async def main():
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set.")

    #openai.api_type = "open_ai"
    #openai.api_key = openai_api_key
    #models = openai.models.list()
    #for m in models.data:
        #print(m.id)
    #    if "embedding" in m.id:
    #        print(m.id)

    kernel.remove_all_services()

    chat_service_id = "chat"

    if selectedService == Service.OpenAI:
        oai_chat_service = OpenAIChatCompletion(
            service_id=chat_service_id,
            api_key=openai_api_key,
            ai_model_id="gpt-3.5-turbo",
        )
        embedding_gen = OpenAITextEmbedding(
            service_id="embedding",
            api_key=openai_api_key,
            ai_model_id="text-embedding-3-small",
        )
        kernel.add_service(oai_chat_service)
        kernel.add_service(embedding_gen)

    from dataclasses import dataclass, field
    from typing import Annotated
    from uuid import uuid4

    

    @vectorstoremodel(collection_name="simple-model")
    @dataclass
    class SimpleModel:
        """Simple model to store some text with a ID."""

        text: Annotated[str, VectorStoreField("data", is_full_text_indexed=True)]
        id: Annotated[str, VectorStoreField("key")] = field(default_factory=lambda: str(uuid4()))
        embedding: Annotated[
            list[float] | str | None, VectorStoreField("vector", dimensions=1536, embedding_generator=embedding_gen)
        ] = None

        def __post_init__(self):
            if self.embedding is None:
                self.embedding = self.text

    records = [
        SimpleModel(text="Your budget for 2024 is $100,000"),
        SimpleModel(text="Your savings from 2023 are $50,000"),
        SimpleModel(text="Your investments are $80,000"),
    ]

    

    in_memory_store = InMemoryStore()

    collection = in_memory_store.get_collection(record_type=SimpleModel)
    await collection.ensure_collection_exists()
    # Add records to the collection
    await collection.upsert(records)

    #for record in records:
     #   print(f"Record ID: {record.id}, Text: {record.text}, Embedding: {record.embedding}")



    async def search_memory_examples(collection: VectorSearchProtocol, questions: list[str]) -> None:
        for question in questions:
            print(f"Question: {question}")
            results = await collection.search(question, top=1)
            async for result in results.results:
                print(f"Answer: {result.record.text}")
                print(f"Score: {result.score}\n")

    # await search_memory_examples(
    #     collection,
    #     questions=[
    #         "What is my budget for 2024?",
    #         "What are my savings from 2023?",
    #         "What are my investments?",
    #     ],
    # )
    
 
    func = kernel.add_function(
        plugin_name="memory",
        function=collection.create_search_function(
            function_name="recall",
            description="Searches the memory for relevant information based on the input query.",
        ),
    )

    async def setup_chat_with_memory(
        kernel: Kernel,
        service_id: str,
    ) -> KernelFunction:
        prompt = """
        ChatBot can have a conversation with you about any topic.
        It can give explicit instructions or say 'I don't know' if
        it does not have an answer.

        Information about me, from previous conversations:
        - {{recall 'budget by year'}} What is my budget for 2024?
        - {{recall 'savings from previous year'}} What are my savings from 2023?
        - {{recall 'investments'}} What are my investments?

        {{$request}}
        """.strip()

        prompt_template_config = PromptTemplateConfig(
            template=prompt,
            execution_settings={
                service_id: kernel.get_service(service_id).get_prompt_execution_settings_class()(service_id=service_id)
            },
        )

        return kernel.add_function(
            function_name="chat_with_memory",
            plugin_name="chat",
            prompt_template_config=prompt_template_config,
        )




    print("Setting up a chat (with memory!)")
    chat_func = await setup_chat_with_memory(kernel, chat_service_id)

    print("Begin chatting (type 'exit' to exit):\n")
    print(
        "Welcome to the chat bot!\
        \n  Type 'exit' to exit.\
        \n  Try asking a question about your finances (i.e. \"talk to me about my finances\")."
    )


    async def chat(user_input: str):
        print(f"User: {user_input}")
        answer = await kernel.invoke(chat_func, request=user_input)
        print(f"ChatBot:> {answer}")


    await chat("What is my budget for 2024?")

    await chat("talk to me about my finances")

    await chat("can I retire")

    await chat("how do my finances compare to the avereage Australian")

    print("Finished running main function.")

if __name__ == "__main__":
    asyncio.run(main())