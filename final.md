# Final summary: LLM Code Assistant (Unit Tests and Docstrings Generator)

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the notebook in this repo.

## 1. Summary

- **What it does:** Paste Python code. Pick "Unit Tests" or "DocStrings Generate". A language model writes unit tests or docstrings (short explanations inside the code) for it.
- **Models in the app:** GPT-4.1, Claude Sonnet 4 and Gemini 2.5 Pro.
- **App:** A Gradio page with live (streamed) output.
- **Type of project:** Prompt engineering. There is no model training.

## 2. Final algorithm and model

- **Method:** 2 prompt sets, 1 for each task. The unit-test prompt asks the model to pick a test framework (for example pytest), state it in 1 comment, and cover normal, boundary, edge and error cases. The docstring prompt asks for PEP-257 docstrings (the standard Python docstring style): a 1-line summary, each parameter, and the return value. It must keep the code and the indentation the same.
- **Models:** `gpt-4.1-2025-04-14`, `claude-sonnet-4-20250514`, `gemini-2.5-pro`.

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | Python code, a task (unit tests or docstrings), and a model. |
| **Output** | Test code, or the same code with docstrings added. |

## 4. Libraries and frameworks

- Python, OpenAI SDK, Anthropic SDK, Google Gemini SDK
- Gradio (web page), python-dotenv
- pytest (the target test framework for Python)

## 5. Pipeline

1. Choose the system prompt and the user prompt for the task.
2. Send the code to the chosen model with streaming on.
3. Show the answer as it arrives.

## 6. What I tried

| What I tried | Result | What it taught me |
|---|---|---|
| 3 frontier models with the same prompts | All 3 work in the app | 1 prompt design can serve many models. |
| 4 open code models (CodeQwen, CodeLlama, StarCoder2, CodeGemma) | Endpoints are set up in the notebook, but they are not in the app menu | Paid endpoints are a cost to plan for. |
| Run the generated tests | Not done in the notebook | The next step is to run the tests and count passes. |

## 7. Problems and fixes

| Problem | Fix |
|---|---|
| The output label must match the task. | Change the label when the user changes the task. |
| Each provider has a different streaming API. | Write 1 stream function for each provider and 1 router function. |
| Generated tests can be wrong. | Not fixed. Run the tests before you trust them. |

## 8. My own contribution

All commits in this repo are mine.

## 9. Impact and results

| Result | Value | Source |
|---|---|---|
| Test pass rate or quality score | Not measured | - |

## 10. Lessons learned

- A clear prompt with rules (framework, edge cases, no logic change) gives better output.
- Always run generated tests.
- Hide provider differences behind 1 function.
