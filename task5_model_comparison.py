import openai
import os
import time
from tabulate import tabulate
from dotenv import load_dotenv

load_dotenv()

try:
    GROQ_API_KEY = os.environ["GROQ_API_KEY"]
except KeyError:
    print("Api key not provided")
    exit()

client = openai.OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")


def chat(prompt: str):
    results = []

    for model in ["meta-llama/llama-4-scout-17b-16e-instruct", "openai/gpt-oss-120b"]:
        start = time.perf_counter()

        response = client.responses.create(
            model=model,
            input=prompt,
        )

        end = time.perf_counter()
        elapsed = end - start

        output = response.output_text
        tokens = response.usage.output_tokens  # type: ignore

        results.append(
            {
                "Model": model,
                "Length": len(output),
                "Tokens": tokens,
                "Time (s)": round(elapsed, 2),
                "Preview": output[:80].replace("\n", " ") + "...",
            }
        )

        print(f"\n=== {model} ===")
        print(output)
        print()

    print("\nComparison Table:")
    print(tabulate(results, headers="keys", tablefmt="grid"))


chat(input("> "))
