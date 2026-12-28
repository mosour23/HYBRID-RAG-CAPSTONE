"""Check that the Groq key works and the model answers, and print the account's rate limits.

Run: python scripts/check_groq.py [model]      (default: GROQ_MODEL, else the pipelines' default)
Exits with an error when the key is missing or rejected, or the model is not available.
"""
import os
import sys

try:
    from dotenv import load_dotenv
    load_dotenv()  # read the key from .env when run locally
except ImportError:
    pass
from groq import APIStatusError, Groq

DEFAULT_MODEL = "openai/gpt-oss-20b"


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else os.getenv("GROQ_MODEL") or DEFAULT_MODEL
    if not os.getenv("GROQ_API_KEY"):
        print("Error: GROQ_API_KEY is not set (.env file or repository secret).")
        return 1
    client = Groq(max_retries=2)
    try:
        raw = client.chat.completions.with_raw_response.create(
            model=model, temperature=0.0, max_completion_tokens=200,
            messages=[{"role": "user", "content": "What is the capital of France? Answer in one word."}])
    except APIStatusError as error:
        print(f"Error: Groq refused the call (HTTP {error.status_code}): {error.message}")
        return 1
    reply = raw.parse()
    print(f"Model {model} answered: {reply.choices[0].message.content!r}")
    print(f"Tokens used: {reply.usage.prompt_tokens} in, {reply.usage.completion_tokens} out")
    for name, value in raw.headers.items():
        if name.lower().startswith("x-ratelimit"):
            print(f"  {name}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
