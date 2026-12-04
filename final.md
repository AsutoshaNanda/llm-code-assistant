# Final summary: LLM Code Assistant (Unit Tests & DocStrings Generator)

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the notebook in this repo.

## 1. Summary

- **What it does:** Paste Python code. Pick "Unit Tests" or "DocStrings Generate". A language model writes unit tests or docstrings for it.
- **Models in the app:** GPT-4.1, Claude Sonnet 4, and Gemini 2.5 Pro.
- **App:** A Gradio page with live (streamed) output.
- **Type of project:** Prompt engineering. There is no model training.

## Words used in this file

| Word | Meaning |
|---|---|
| **Unit test** | A small program that checks 1 part of the code, for example that a function returns the correct value. |
| **pytest** | A popular Python tool that finds and runs unit tests. |
| **Docstring** | A short explanation inside a Python function: what it does, its inputs, and its output. |
| **PEP-257** | The standard style for Python docstrings. |
| **Edge case** | An unusual input, for example an empty list or a very large number. |
| **Streaming** | The answer appears word by word while the model writes it. |

## 2. Final algorithm and model

- **Method:** 2 prompt sets, 1 for each task.
  - **Unit tests:** The model picks a test framework (for example pytest), states it in 1 comment at the top, and covers normal, boundary, edge, and error cases.
  - **Docstrings:** The model adds PEP-257 docstrings (a 1-line summary, each parameter, and the return value). It must keep the code and the indentation the same.
- **Models:** `gpt-4.1-2025-04-14`, `claude-sonnet-4-20250514`, `gemini-2.5-pro`.

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | Python code, a task (unit tests or docstrings), and a model. |
| **Output** | Test code, or the same code with docstrings added. |

**1 example.** Input: the sample program in the notebook (a maximum-subarray-sum program), the task "Unit Tests", and GPT-4.1. Output: a test file that starts with a line such as `# Using pytest for its simplicity and readability`, then test functions for the normal, boundary, edge, and error cases that the prompt asks for. Error cases use `pytest.raises`.

## 4. Libraries and frameworks

- Python, OpenAI SDK, Anthropic SDK, Google Gemini SDK
- Gradio (web page), python-dotenv
- pytest (the target test framework for Python)

## 5. Pipeline

1. Choose the system prompt and the user prompt for the task.
2. Send the code to the chosen model with streaming on.
3. Show the answer as it arrives.

## 6. How I checked the output

- **Manual reading:** The app shows the generated tests and docstrings for a person to read.
- **Not done:** The notebook does not run the generated tests. So the pass rate and the correctness of the tests are unknown. A generated test can itself be wrong.
- **Not measured:** No quality score for the docstrings.

## 7. What I tried

| What I tried | What it is | Result | What I learned |
|---|---|---|---|
| 3 frontier models | GPT-4.1, Claude Sonnet 4, Gemini 2.5 Pro with the same prompts | All 3 work in the app | 1 prompt design can serve many models. |
| 4 open code models | CodeQwen, CodeLlama, StarCoder2, CodeGemma on paid Hugging Face endpoints | Set up in the notebook, but not in the app menu | Paid endpoints are a cost to plan for. |

## 8. Problems and fixes

| Problem | Fix |
|---|---|
| The output label must match the task. | Change the label when the user changes the task. |
| Each provider has a different streaming API. | Write 1 stream function for each provider and 1 router function. |
| Generated tests can be wrong. | Not fixed. Run the tests before you trust them. |

## 9. How to repeat the result

| Item | What the repo has |
|---|---|
| Models | Fixed model versions (for example `gpt-4.1-2025-04-14`). No temperature is set, so the output can change between runs. |
| Library versions | Not fixed. There is no `requirements.txt` file. |
| Tests | No tests for the app itself. |
| How to run | Put the API keys in a `.env` file and run [Unit Tests & DocStrings Generator.ipynb](Unit%20Tests%20%26%20DocStrings%20Generator.ipynb). |

## 10. Impact and results

No measured results. This is a learning project about prompt design for code tasks.

## 11. Lessons learned

- A clear prompt with rules (framework, edge cases, no logic change) gives better output.
- Always run generated tests, and count how many pass.
- Hide provider differences behind 1 function.
