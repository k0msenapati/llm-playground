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
response = client.responses.create(model="qwen/qwen3-32b", input="What is Python?")

print(response.output_text)
print("Tokens:", response.usage.output_tokens) # type: ignore
