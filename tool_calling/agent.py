"""
Sprint 4: the agent (tool calling loop), built without any framework.
Step 3 adds: answer cache + latency timing.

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

Cache: a repeated question (same role, same documents) is answered from data/cache/ with no API calls.
Timing: every run prints where the time went (LLM vs each tool) and is logged to data/logs/agent_runs.jsonl,
so the evaluation step can report real latency numbers.

Usage (from Gen_AI/):
    python tool_calling\\agent.py "Who owns payments-service and which channel do I page?"
    python tool_calling\\agent.py --role hr "Has Arjun Mehta finished his training?"
    python tool_calling\\agent.py --no-cache "How many sick days do I get?"     # always ask the model
    python tool_calling\\agent.py --role manager          # chat mode: keeps the conversation history
"""
import argparse
import json
import os
import time

from dotenv import load_dotenv

from tools import ROLE_TAGS, TOOL_REGISTRY, TOOLS, run_tool   # also adds Injestion_phase_1/ and retrieval/ to the path
import cache
from config import BASE_DIR, LLM_MODEL, PROVIDER, llm_client  # Injestion_phase_1/config.py
from query import clean_answer, llm_options, with_no_think    # retrieval/query.py

load_dotenv()
MAX_STEPS = 6     # model -> tools -> model ... at most 6 rounds per question, so it can never loop forever
LOG_FILE = BASE_DIR / "data" / "logs" / "agent_runs.jsonl"

INSTRUCTIONS = """You are the SwiftPay knowledge assistant. The user's role is: {role}.
Rules:
- Answer ONLY from tool results. Never use outside knowledge.
- Pick the specific tool when one fits; otherwise use search_documents.
- For search_documents, use the user's question in their own words as the query. Don't turn it into a long keyword list.
- Read every search result carefully, including table rows, before deciding the answer is missing.
- If the results don't contain the answer, search once more with different wording before replying Not found.
- Never do arithmetic yourself: use calculate, or the numbers a tool already computed.
- You may call several tools, in parallel or one after another, before answering.
- Cite the "source" of every fact, e.g. (POL-HR-010 | 5.2 Hotel limits per night).
- If a tool returns access_denied, tell the user they don't have access. Never guess the data.
- If no tool result contains the answer, reply exactly: Not found in the documents."""


def ms_since(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def run_agent(user_input: str, role: str, history: list, client, use_cache: bool = True) -> dict:
    start = time.perf_counter()

    # Cache check. Only for a fresh question: a follow-up ("who is HIS manager?") depends on earlier turns.
    cacheable = use_cache and not history
    if cacheable:
        cached_answer = cache.get(user_input, role)
        if cached_answer:
            history += [{"role": "user", "content": user_input}, {"role": "assistant", "content": cached_answer}]
            return {"answer": cached_answer, "cached": True, "steps": 0, "total_ms": ms_since(start),
                    "llm_ms": 0, "tool_ms": {}, "usage": {"input_tokens": 0, "output_tokens": 0}}

    # 1-2. Receive the user input and store it in the conversation history
    history.append({"role": "user", "content": user_input})
    llm_ms, tool_ms = 0, {}
    usage = {"input_tokens": 0, "output_tokens": 0}

    # 3. Start the agent loop
    for step in range(1, MAX_STEPS + 1):

        # 4. Send the request (conversation so far + tools) to the LLM
        llm_start = time.perf_counter()
        response = client.responses.create(
            model=LLM_MODEL,
            instructions=with_no_think(INSTRUCTIONS.format(role=role)),
            input=history,
            tools=TOOLS,
            **llm_options(),
        )
        llm_ms += ms_since(llm_start)
        usage["input_tokens"] += response.usage.input_tokens
        usage["output_tokens"] += response.usage.output_tokens

        # 5. Check for tool calls
        tool_calls = [item for item in response.output if item.type == "function_call"]

        # 6. Save the LLM response in the history (its tool calls, or its final answer)
        history.extend(response.output)

        if not tool_calls:                      # no tool requested -> this is the final answer
            answer = clean_answer(response.output_text)
            if cacheable:
                cache.put(user_input, role, answer)
            return {"answer": answer, "cached": False, "steps": step, "total_ms": ms_since(start),
                    "llm_ms": llm_ms, "tool_ms": tool_ms, "usage": usage}

        for tool_call in tool_calls:
            # 7-8. Execute the selected tool from TOOL_REGISTRY and get its result
            arguments = json.loads(tool_call.arguments)
            tool_start = time.perf_counter()
            result = run_tool(tool_call.name, arguments, role)
            took = ms_since(tool_start)
            tool_ms[tool_call.name] = tool_ms.get(tool_call.name, 0) + took

            # Printed only when a function call actually happens
            print(f"Step {step}")
            print("Tool:", tool_call.name)
            print("Arguments:", arguments)
            print("Result:", json.dumps(result, ensure_ascii=False)[:300])
            print(f"Time: {took} ms")
            print()

            # 9. Send the tool result back to the LLM, matched to its call by call_id
            history.append({
                "type": "function_call_output",
                "call_id": tool_call.call_id,
                "output": json.dumps(result, ensure_ascii=False),
            })

    # 10. Stop when the step limit is reached (not cached)
    return {"answer": "Maximum agent steps reached.", "cached": False, "steps": MAX_STEPS, "total_ms": ms_since(start),
            "llm_ms": llm_ms, "tool_ms": tool_ms, "usage": usage}


def report(question: str, role: str, out: dict) -> None:
    """Print the answer + where the time went, and log the run for the evaluation step."""
    print("Answer:", out["answer"])
    if out["cached"]:
        print(f"\n[cache HIT: {out['total_ms']} ms, 0 tokens]")
    else:
        tools = ", ".join(f"{name} {ms} ms" for name, ms in out["tool_ms"].items()) or "none"
        print(f"\n[cache miss: total {out['total_ms']} ms | LLM {out['llm_ms']} ms | tools: {tools} | "
              f"{out['steps']} step(s) | tokens {out['usage']['input_tokens']} in / {out['usage']['output_tokens']} out]")

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as log:
        log.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "question": question, "role": role,
                              **{k: v for k, v in out.items() if k != "answer"}}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SwiftPay agent: RAG + tool calling")
    parser.add_argument("question", nargs="*", help="Leave empty for chat mode")
    parser.add_argument("--role", default="employee", choices=list(ROLE_TAGS),
                        help="Set by our code (a login in a real app), never by the model")
    parser.add_argument("--no-cache", action="store_true", help="Always ask the model")
    args = parser.parse_args()

    client = llm_client()
    history = []     # the conversation history: user messages, tool calls, tool results, answers
    print(f"Provider: {PROVIDER} | LLM: {LLM_MODEL}")
    print(f"Role: {args.role}   |   {len(TOOL_REGISTRY)} tools: {', '.join(TOOL_REGISTRY)}\n")

    if args.question:
        question = " ".join(args.question)
        report(question, args.role, run_agent(question, args.role, history, client, not args.no_cache))
    else:
        # CONCEPT DEMO chat loop: keeps the history, so follow-up questions work. Type 'exit' to stop.
        while True:
            question = input("You: ").strip()
            if question.lower() in ("exit", "quit", ""):
                break
            report(question, args.role, run_agent(question, args.role, history, client, not args.no_cache))
            print()

