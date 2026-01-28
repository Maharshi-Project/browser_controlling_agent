from __future__ import annotations
import asyncio
import os
from pydantic import BaseModel, Field
from pydantic.types import SecretStr

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

from agents import(
    Agent,
    RunContextWrapper,
    Runner,
    add_trace_processor,
    function_tool,
    TResponseInputItem
)

from browser_use import Agent as BrowserAgent, Browser


## CONTEXT : To maintain the memroy of agent (for each session the memory should be persistant)

api_key = os.getenv("GEMINI_API_KEY")

class ProductComparisonContext(BaseModel):
    productModel1: str = Field(default="", description="The first product provided by the user")
    productModel2: str = Field(default="", description="The second product provided by the user")
    productModel1FeatureData: str = Field(default="", description="Raw data about the first product")
    productModel2FeatureData: str = Field(default="", description="Raw data about the second product")
    ComparisonMarkdown: str = Field(default="", description="A structured markdown table comparing both products")

## TOOLS

@function_tool(
    name_override="online_search",
    description_override="Searches online for product features and specifications."
)
async def online_search(
    context: RunContextWrapper[ProductComparisonContext],
    query: str
) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    llm = ChatGoogleGenerativeAI(model='gemini-2.0-flash-lite', api_key=SecretStr(api_key))
    agent = BrowserAgent(
        task=f"Find detailed specifications and features of {query} and return structured data.",
        llm = llm,
        browser=Browser()
    )
    history = await agent.run()

    ## Update the context with the extracted context
    if context.context.productModel1 == "":
        context.context.productModel1FeatureData = history.extracted_content()
    else:
        context.context.productModel2FeatureData = history.extracted_content()
    print("Updated context - ", context.context)
    return history.extracted_content()

## AGENTS

# 1. Online search agent
online_search_agent = Agent[ProductComparisonContext](
    name = "Online Search Agent",
    model='gemini-2.0-flash-lite',
    handoff_description = "An agent that searches for product specifications online.",
    instructions = """
    You are an Online Search Agent. Your goal is to fetch detailed specifications for a product model.
    # Routine:
    1. Use the `online_search` tool to get specifications for the given product model.
    2. Save the retrieved information in the context.
    """,
    tools = [online_search],
)

# 2. Triage agent
triage_agent = Agent[ProductComparisonContext](
    name = "Triage Agent",
    model='gemini-2.0-flash-lite',
    handoff_description = "An agent that delegates tasks to the correct sub-agents.",
    instructions = """
    You are a Triage Agent. Your goal is to coordinate the process of product comparison. You have to
    delegate tasks to the Online Search Agent.
    # Sequence:
    1. Receive two product model names from the user.
    2. Handoff the first product model to the `Online Search Agent`.
    3. Handoff the second product model to the `Online Search Agent`.
    4. Return the proper comparison in table form in markdown format string.


    """,
    handoffs=[online_search_agent],
)

## RUNNER

async def main():
    context = ProductComparisonContext()
    product1 = input("Please enter product 1: ")
    product2 = input("Please enter product 2: ")
    context.productModel1 = product1
    context.productModel2 = product2
    input_items: list[TResponseInputItem] = [{"content": f"{product1} vs {product2}", "role":"user"}]
    result = await Runner.run(triage_agent, input_items, context=context)

    print("Final Comparison Markdown:")
    print(result)

    # save the final result to a file in same folder
    with open("comparison.md", "w") as f:
        f.write(result.final_output)
    print("Comparison saved to comparison.md file")


if __name__ == "__main__":
    asyncio.run(main())