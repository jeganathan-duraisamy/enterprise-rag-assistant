"""
Sprint 4, part 2: the agent (tool calling loop), built without any framework.

The tool calling flow:
    1. Send the question + TOOLS to the model
    2. The model answers directly, OR returns one or more function calls (tool name + arguments)
    3. Our code runs each function from TOOL_REGISTRY
    4. Send the tool results back to the model (function_call_output)
    5. The model writes the final answer, or asks for more tools -> repeat (at most MAX_STEPS times)

The 10 agent steps in the code below:
    1 receive user input        2 store conversation        3 start agent loop
    4 send request to LLM       5 check for tool calls      6 save LLM response
    7 execute selected tool     8 get tool result           9 send tool result back to LLM
    10 repeat until final answer or MAX_STEPS reached

Usage (from Gen_AI/):
    python tool_calling\\agent.py "Who owns payments-service and which channel do I page?"
    python tool_calling\\agent.py "I stayed 3 nights in Mumbai at 5,500 a night. Is that within the limit, and by how much am I over?"
    python tool_calling\\agent.py --role hr "Has Arjun Mehta finished his training, and how many sick days are left if he took 4?"
    python tool_calling\\agent.py --role manager          # chat mode: keeps the conversation history between questions
"""
import argparse
import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from tools import ROLE_TAGS, TOOL_REGISTRY, TOOLS, run_tool

load_dotenv()

LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
MAX_STEPS = 6     # model -> tools -> model ... at most 6 rounds per question, so it can never loop forever

INSTRUCTIONS = """You are the SwiftPay knowledge assistant. The user's role is: {role}.
Rules:
- Answer ONLY from tool results. Never use outside knowledge.
- Pick the specific tool when one fits; otherwise use search_documents.
- Never do arithmetic yourself: use calculate, or the numbers a tool already computed.
- You may call several tools, in parallel or one after another, before answering.
- Cite the "source" of every fact, e.g. (POL-HR-010 | 5.2 Hotel limits per night).
- If a tool returns access_denied, tell the user they don't have access. Never guess the data.
- If no tool result contains the answer, reply exactly: Not found in the documents."""


def run_agent(user_input: str, role: str, history: list, client: OpenAI) -> str:
    # 1-2. Receive the user input and store it in the conversation history
    history.append({"role": "user", "content": user_input})

    # 3. Start the agent loop
    for step in range(1, MAX_STEPS + 1):

        # 4. Send the request (conversation so far + tools) to the LLM
        response = client.responses.create(
            model=LLM_MODEL,
            instructions=INSTRUCTIONS.format(role=role),
            input=history,
            tools=TOOLS,
            reasoning={"effort": "low"},
        )

        # 5. Check for tool calls
        tool_calls = [item for item in response.output if item.type == "function_call"]

        # 6. Save the LLM response in the history (its tool calls, or its final answer)
        history.extend(response.output)

        if not tool_calls:                      # no tool requested -> this is the final answer
            return response.output_text

        for tool_call in tool_calls:
            # 7-8. Execute the selected tool from TOOL_REGISTRY and get its result
            arguments = json.loads(tool_call.arguments)
            result = run_tool(tool_call.name, arguments, role)

            # Printed only when a function call actually happens
            print(f"Step {step}")
            print("Tool:", tool_call.name)
            print("Arguments:", arguments)
            print("Result:", json.dumps(result, ensure_ascii=False)[:300])
            print()

            # 9. Send the tool result back to the LLM, matched to its call by call_id
            history.append({
                "type": "function_call_output",
                "call_id": tool_call.call_id,
                "output": json.dumps(result, ensure_ascii=False),
            })

    # 10. Stop when the step limit is reached
    return "Maximum agent steps reached."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SwiftPay agent: RAG + tool calling")
    parser.add_argument("question", nargs="*", help="Leave empty for chat mode")
    parser.add_argument("--role", default="employee", choices=list(ROLE_TAGS),
                        help="Set by our code (a login in a real app), never by the model")
    args = parser.parse_args()

    client = OpenAI()
    history = []     # the conversation history: user messages, tool calls, tool results, answers
    print(f"Role: {args.role}   |   {len(TOOL_REGISTRY)} tools: {', '.join(TOOL_REGISTRY)}\n")

    if args.question:
        print("Answer:", run_agent(" ".join(args.question), args.role, history, client))
    else:
        # CONCEPT DEMO chat loop: keeps the history, so follow-up questions work. Type 'exit' to stop.
        while True:
            question = input("You: ").strip()
            if question.lower() in ("exit", "quit", ""):
                break
            print("Agent:", run_agent(question, args.role, history, client), "\n")
