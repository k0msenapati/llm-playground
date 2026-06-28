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
history = list()


def chat(user_message):
    history.append({"role": "user", "content": user_message})

    response = client.responses.create(model="qwen/qwen3-32b", input=history)
    bot_reply = response.output_text

    history.append({"role": "assistant", "content": bot_reply})

    return bot_reply, response.usage.output_tokens  # type: ignore


print("=" * 20)
print("WELCOME")
print("=" * 20)

while 1:
    t = input("> ")

    if t in ("exit", "quit"):
        break
    elif t in ("clear", "reset"):
        history = list()
    else:
        output, tokens = chat(user_message=t)
        print("=" * 20)
        print("OUTPUT")
        print("=" * 20)
        print(output)

        print()

        print("=" * 20)
        print("TOKENS USED")
        print("=" * 20)
        print(tokens)
