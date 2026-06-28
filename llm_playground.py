from dataclasses import dataclass, asdict
from datetime import datetime
import openai
import os
import json
from dotenv import load_dotenv

load_dotenv()

try:
    GROQ_API_KEY = os.environ["GROQ_API_KEY"]
except KeyError:
    print("Api key not provided")
    exit()


class Config:
    DEFAULT_MODEL = "llama-3.1-8b-instant"
    DEFAULT_TEMP = 0.7
    DEFAULT_MAX_TOKENS = 200
    DEFAULT_TOP_P = 1.0
    SUPPORTED_MODELS = ["llama-3.1-8b-instant", "openai/gpt-oss-120b"]
    MODEL_COST = {
        "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
        "openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
    }

    @classmethod
    def estimate_cost(
        cls, model: str, prompt_tokens: int, completion_tokens: int
    ) -> float:
        cost: float = cls.MODEL_COST[model]["input"] * (
            prompt_tokens / 1_000_000
        ) + cls.MODEL_COST[model]["output"] * (completion_tokens / 1_000_000)

        return cost


@dataclass
class ResponseRecord:
    prompt: str
    response: str
    model: str
    temperature: float
    max_tokens: int
    top_p: float
    prompt_tokens: int
    completion_tokens: int
    timestamp: str

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cost(self) -> float:
        return Config.estimate_cost(
            self.model, self.prompt_tokens, self.completion_tokens
        )


class LLMClient:
    def __init__(
        self, api_key: str, base_url: str = "https://api.groq.com/openai/v1"
    ) -> None:
        self.client = client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def generate(
        self,
        prompt: str,
        model: str = Config.DEFAULT_MODEL,
        temperature: float = Config.DEFAULT_TEMP,
        max_tokens: int = Config.DEFAULT_MAX_TOKENS,
        top_p: float = Config.DEFAULT_TOP_P,
    ) -> ResponseRecord:
        try:
            response = self.client.responses.create(
                input=prompt,
                model=model,
                temperature=temperature,
                max_output_tokens=max_tokens,
                top_p=top_p,
            )

            return ResponseRecord(
                prompt=prompt,
                response=response.output_text,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                prompt_tokens=response.usage.input_tokens,  # type: ignore
                completion_tokens=response.usage.output_tokens,  # type: ignore
                timestamp=datetime.now().isoformat(),
            )
        except Exception as e:
            raise RuntimeError(f"LLM request failed: {e}")

    def chat(
        self,
        messages: list,
        model: str = Config.DEFAULT_MODEL,
        temperature: float = Config.DEFAULT_TEMP,
        max_tokens: int = Config.DEFAULT_MAX_TOKENS,
    ):
        try:
            response = self.client.responses.create(
                input=messages,
                model=model,
                temperature=temperature,
                max_output_tokens=max_tokens,
            )

            return ResponseRecord(
                prompt=messages[-1]["content"],
                response=response.output_text,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=response.top_p,  # type: ignore
                prompt_tokens=response.usage.input_tokens,  # type: ignore
                completion_tokens=response.usage.output_tokens,  # type: ignore
                timestamp=datetime.now().isoformat(),
            )
        except Exception as e:
            raise RuntimeError(f"LLM request failed: {e}")


class SessionManager:
    def __init__(self) -> None:
        self.conversation = list()

    def add_user_message(self, text: str):
        self.conversation.append({"role": "user", "content": text})

    def add_assistant_message(self, text: str):
        self.conversation.append({"role": "assistant", "content": text})

    def get_messages(self):
        return self.conversation

    def clear(self):
        self.conversation.clear()

    def display(self):
        for conv in self.conversation:
            print("You:" if conv["role"] == "user" else "Assistant:", conv["content"])
            if conv["role"] == "assistant":
                print()


class HistoryManager:
    def __init__(self) -> None:
        self.history: list[ResponseRecord] = list()

    def add(self, record: ResponseRecord):
        self.history.append(record)

    def display_all(self):
        for i, record in enumerate(self.history, start=1):
            print(f"{i}. {record.model}")
            print("Prompt:", record.prompt)
            print("Response:", record.response[:300])
            print()

    def filter_by_model(self, model):
        return [r for r in self.history if r.model == model]

    def token_stats(self):
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_cost = 0

        for record in self.history:
            total_prompt_tokens += record.prompt_tokens
            total_completion_tokens += record.completion_tokens
            total_cost += record.cost

        return {
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_cost": total_cost,
        }

    def export_json(self, filename):
        with open(filename, mode="w") as fout:
            json.dump([asdict(record) for record in self.history], fout, indent=4)

    def export_text(self, filename):
        with open(filename, mode="w") as fout:
            lines = []
            for record in self.history:
                lines.append(f"Prompt: {record.prompt}\n")
                lines.append(f"Response: {record.response}\n")
                lines.append(f"Tokens: {record.completion_tokens}\n")
                lines.append(f"Cost: {record.cost}\n")

            fout.writelines(lines)


class Playground:
    def __init__(self) -> None:
        self.client: LLMClient = LLMClient(GROQ_API_KEY)
        self.history_manager: HistoryManager = HistoryManager()
        self.session_manager: SessionManager = SessionManager()

    def single_prompt_mode(self):
        prompt = input("Enter prompt: ")

        model = input(f"Model ({', '.join(Config.SUPPORTED_MODELS)}): ").strip()

        if model not in Config.SUPPORTED_MODELS:
            model = Config.DEFAULT_MODEL

        temp = get_valid_float("Temperature (0-2): ", 0, 2)
        max_tokens = get_valid_int("Max tokens (50-500): ", 50, 500)

        record = self.client.generate(
            prompt=prompt,
            model=model,
            temperature=temp,
            max_tokens=max_tokens,
        )

        self.history_manager.add(record)

        print("\n=== Response ===")
        print(record.response)
        print()
        print(f"Tokens: {record.total_tokens}")
        print(f"Cost: ${record.cost:.6f}")

    def conversation_mode(self):
        print("Type /exit to leave")
        print("Type /clear to clear conversation")
        print()

        while True:
            user_input = input("You: ")

            if user_input == "/exit":
                break

            if user_input == "/clear":
                self.session_manager.clear()
                print("Conversation cleared")
                continue

            self.session_manager.add_user_message(user_input)

            record = self.client.chat(self.session_manager.get_messages())

            self.session_manager.add_assistant_message(record.response)
            self.history_manager.add(record)

            print()
            print("Assistant:", record.response)
            print()

    def compare_models(self):
        prompt = input("Enter prompt: ")

        records = []

        for model in Config.SUPPORTED_MODELS:
            record = self.client.generate(prompt=prompt, model=model)
            records.append(record)

        for record in records:
            print("=" * 50)
            print(record.model)
            print("=" * 50)
            print(record.response)
            print(f"Tokens: {record.total_tokens}")
            print(f"Cost: ${record.cost:.6f}")
            print()

    def parameter_tuning(self):
        prompt = input("Prompt: ")

        temperatures = [0.5, 1.0, 1.5]

        for temp in temperatures:
            record = self.client.generate(prompt=prompt, temperature=temp)

            self.history_manager.add(record)

            print("=" * 40)
            print(f"Temperature: {temp}")
            print(record.response)
            print()

    def view_history(self):
        self.history_manager.display_all()

        stats = self.history_manager.token_stats()

        print("=== Stats ===")
        print("Prompt Tokens:", stats["total_prompt_tokens"])
        print("Completion Tokens:", stats["total_completion_tokens"])
        print("Total Cost:", stats["total_cost"])

    def export_results(self):
        choice = input("1 JSON / 2 TXT: ")

        filename = input("Filename: ")

        if choice == "1":
            self.history_manager.export_json(filename)

        elif choice == "2":
            self.history_manager.export_text(filename)

        print("Export complete")

    def show_menu(self):
        print()
        print("""
=== LLM Playground ===
1. Single Prompt
2. Conversation Mode
3. Compare Models
4. Parameter Tuning
5. View History
6. Export Results
7. Exit
""".strip())
        print()

    def run(self):
        while True:
            try:
                self.show_menu()
                choice = input("Choice: ").strip()
                print()

                if choice == "1":
                    self.single_prompt_mode()

                elif choice == "2":
                    self.conversation_mode()

                elif choice == "3":
                    self.compare_models()

                elif choice == "4":
                    self.parameter_tuning()

                elif choice == "5":
                    self.view_history()

                elif choice == "6":
                    self.export_results()

                elif choice == "7":
                    print()
                    print("Exiting LLM Playground...")
                    break

                else:
                    print()
                    print("Invalid choice. Enter 1-7.")

            except KeyboardInterrupt:
                print()
                print("\nInterrupted by user. Exiting...")
                break

            except RuntimeError as e:
                print()
                print(f"\nRuntime Error: {e}")

            except ValueError as e:
                print()
                print(f"\nInvalid Input: {e}")

            except Exception as e:
                print()
                print(f"\nUnexpected Error: {e}")


def get_valid_int(prompt, min_val, max_val):
    while True:
        try:
            value = int(input(prompt))
            if min_val <= value <= max_val:
                return value
            print(f"Enter between {min_val} and {max_val}")
        except ValueError:
            print("Invalid input")


def get_valid_float(prompt, min_val, max_val):
    while True:
        try:
            value = float(input(prompt))
            if min_val <= value <= max_val:
                return value
            print(f"Enter between {min_val} and {max_val}")
        except ValueError:
            print("Invalid input")


def main():
    playground = Playground()
    playground.run()


if __name__ == "__main__":
    main()
