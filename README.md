# LLM Playground

A command-line Python playground and set of task scripts to explore LLM APIs, parameters, memory, and model comparisons using the Groq API.


## Features

- **Interactive Playground (`llm_playground.py`)**:
  - **Single Prompt**: Run prompts with configurable model, temperature, and max tokens.
  - **Conversation Mode**: Chat with the model retaining session history (supports `/clear` and `/exit`).
  - **Compare Models**: Compare responses, token counts, and cost estimates across different models.
  - **Parameter Tuning**: Test prompts across different temperatures (0.5, 1.0, 1.5).
  - **History & Cost Tracking**: View total prompt/completion tokens used and cost estimates.
  - **Exporting**: Save history to JSON or TXT reports.
- **Task Scripts**:
  - `task1_first_call.py`: First call to Groq API.
  - `task2_temperature_comparison.py`: Compare output variations with temperatures 0.1, 0.7, and 1.5.
  - `task3_token_counter.py`: Compare tiktoken-estimated tokens against actual api input tokens.
  - `task4_chatbot.py`: Run an interactive CLI chatbot with conversational memory.
  - `task5_model_comparison.py`: Compare output text and response time across different LLMs side-by-side.


## Installation & Setup

1. **Clone the repository** and navigate to the project directory:
   ```bash
   git clone https://github.com/k0msenapati/llm-playground.git
   cd llm-playground
   ```

2. **Configure Environment Variables**:
   Create a `.env` file from the example:
   ```bash
   cp .env.example .env
   ```
   Open the `.env` file and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

3. **Install and Use `uv`**:
   This project uses [uv](https://github.com/astral-sh/uv) for Python project and package management.

   If you don't have `uv` installed, you can install it using:
   ```bash
   # On macOS/Linux:
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   
   All dependencies and environments will be managed automatically when running scripts with `uv run`.


## Usage

### 1. Run the LLM Playground CLI
Start the main playground menu using `uv run`:
```bash
uv run llm_playground.py
```

### 2. Run Individual Task Scripts
Run any task script:
```bash
uv run task1_first_call.py
uv run task2_temperature_comparison.py
uv run task3_token_counter.py
uv run task4_chatbot.py
uv run task5_model_comparison.py
```


## Assignment Information

### Source
These exercises are from Day 2 of the [RAG-ZERO-HERO-10DAYS](https://github.com/k0msenapati/RAG-ZERO-HERO-10DAYS/) repository.

