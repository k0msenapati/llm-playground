import openai
import os
from dotenv import load_dotenv

load_dotenv()

try:
    GROQ_API_KEY = os.environ["GROQ_API_KEY"]
except KeyError:
    print("Api key not provided")
    exit()

client = openai.OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")


def chat(prompt: str):
    for temp in [0.1, 0.7, 1.5]:
        response = client.responses.create(
            model="qwen/qwen3-32b",
            input=prompt,
            temperature=temp,
        )
        print("=" * 20)
        print("Temperature used:", temp)
        print("Response:\n", response.output_text)
        print("=" * 20)


chat("Write a haiku about coding")
