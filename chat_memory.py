"""
Sprint 2: Chat memory (CONCEPT DEMO, NOT PRODUCTION CODE)

What this shows:
  The LLM is stateless: every API call starts from zero and remembers nothing.
  To have a conversation, OUR application keeps the history in a list and
  sends the whole list again on every call.

What this does NOT do (on purpose):
  - The `while True` loop and the ever-growing `history` list are only for
    showing the idea. In a real app the history cannot grow forever: it is
    limited by the model's context window and by token cost.
  - Real limits (context window, token limits, how much to keep) are handled
    in the RAG build, where we decide exactly what goes into each prompt.

Run:  python chat_memory.py      (type 'exit' to quit)
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()                                   # reads OPENAI_API_KEY from .env
MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

history = []                                        # the conversation memory lives here

while True:
    user_text = input("\nYou: ").strip()
    if user_text.lower() in ("exit", "quit"):
        break

    # 1) Add the user's message to the history
    history.append({"role": "user", "content": user_text})

    # 2) Send the FULL history, not only the new message
    response = client.responses.create(
        model=MODEL,
        instructions="You are a helpful assistant.",
        input=history,
        reasoning={"effort": "low"},
    )
    answer = response.output_text

    # 3) Add the model's answer to the history, so the next call knows it
    history.append({"role": "assistant", "content": answer})

    print(f"AI: {answer}")
    # input_tokens grows every turn, because we resend the whole conversation
    print(f"[turns: {len(history) // 2} | input tokens: {response.usage.input_tokens}]")
