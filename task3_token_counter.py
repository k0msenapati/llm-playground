import openai
import tiktoken
import os
from dotenv import load_dotenv

load_dotenv()

try:
    GROQ_API_KEY = os.environ["GROQ_API_KEY"]
except KeyError:
    print("Api key not provided")
    exit()

client = openai.OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")

prompt = "What is Python?"

enc = tiktoken.get_encoding("cl100k_base")

tokens = enc.encode(prompt)
estimated_tokens = len(tokens)

response = client.responses.create(model="qwen/qwen3-32b", input=prompt)

print("Estimated tokens:", estimated_tokens)
print("Actual tokens:", response.usage.input_tokens) # type: ignore
