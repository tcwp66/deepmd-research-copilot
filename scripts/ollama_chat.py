import argparse

import httpx
from openai import OpenAI


OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "qwen2.5:7b-instruct"


def ask_ollama(question: str, model: str = DEFAULT_MODEL) -> str:
    client = OpenAI(
        base_url=OLLAMA_BASE_URL,
        api_key="ollama",
        http_client=httpx.Client(trust_env=False),
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一个严谨、简洁的中文科研助手。"},
            {"role": "user", "content": question},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content


def main():
    parser = argparse.ArgumentParser(description="Call local Ollama through OpenAI SDK.")
    parser.add_argument("question", help="Question to ask the local model.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name.")
    args = parser.parse_args()

    print(ask_ollama(args.question, model=args.model))


if __name__ == "__main__":
    main()
