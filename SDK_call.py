import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()                                  # reads OPENAI_API_KEY from .env
MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

response = client.responses.create(
    model=MODEL,
    instructions="You are a concise assistant for an IT operations team.",
    input=[{"role": "user", "content": "In one sentence, what is an SOP?"}],
    reasoning={"effort": "low"},
    max_output_tokens=300,
)

print("Answer :", response.output_text)            # SDK shortcut for the text
print("Tokens :", response.usage.input_tokens, "in /", response.usage.output_tokens, "out")
