# Typesafe Classification with Ollama

A set of small, numbered examples for experimenting with structured, typed classification using a local model ("Jev", served as `tev1:latest`) on [Ollama](https://ollama.com/). The examples start with a single classifier call and build up to using the classifier as LangChain agent middleware.

## Examples

Each script is standalone and prints its results as bordered boxes, including latency.

| Script                                                           | What it shows                                                                                                                                                                                                  |
| ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [01-hello-jev.py](01-hello-jev.py)                               | Hello world. Classifies an incident report with three questions (`urgent`, `team`, `severity`) and routes it: page on-call if `urgent` is above `0.8`, otherwise open a support ticket.                         |
| [02-three-primitives.py](02-three-primitives.py)                 | The three question types on one support ticket, answered in a single parallel call: `Choice` (department), `Noul` (urgent, yes/no with `NoulCriteria`), and `Score` (frustration, ordered levels from 0).        |
| [03-messages-and-states.py](03-messages-and-states.py)           | Passing richer state: a refund policy plus a `HumanMessage`/`AIMessage` conversation. Questions refer to state keys by name and decide `eligible` (Noul) and `next_step` (Choice).                              |
| [04-model-router-middleware.py](04-model-router-middleware.py)   | `ModelRouterMiddleware`: Jev picks a `fast` (`llama3.1:8b`) or `powerful` (`glm-4.7-flash`) model per request. Prints the route, confidence, model used, and answer for a trivial and a complex task.           |
| [05-automode-middleware.py](05-automode-middleware.py)           | `AutoModeMiddleware`: gates the `delete_note` tool with the classifier. A prompt-injected note tries to make the agent delete another note, and the middleware blocks calls the user didn't request.            |

### Question types

| Type     | Answer                                                          | Result access                                  |
| -------- | --------------------------------------------------------------- | ---------------------------------------------- |
| `Noul`   | Probability of yes (0 to 1)                                     | `response.nouls[name].noul`                    |
| `Choice` | One label from unordered options, with confidence and per-label probabilities | `response.choices[name].choice`, `.confidence`, `.probabilities` |
| `Score`  | One level from an ordered scale numbered from 0                 | `response.scores[name].score`, `.confidence`, `.probabilities` |

## Requirements and Setup

- Python 3.14 (`requires-python = ">=3.14,<3.15"`; see `.python-version`; `uv` installs it automatically)
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [Ollama](https://ollama.com/) running locally on `http://localhost:11434` with these models pulled:
  - `tev1:latest` (the classifier, used by every example)
  - `llama3.1:8b` (examples 04 and 05)
  - `glm-4.7-flash` (example 04)

Install the dependencies from the repository root:

```bash
uv sync
```

Environment variables are loaded from a `.env` file via `python-dotenv` (`load_dotenv()`). The `.env` file is local and should not be committed.

## Run

Make sure the Ollama service is running, then run any example:

```bash
uv run 01-hello-jev.py
uv run 02-three-primitives.py
uv run 03-messages-and-states.py
uv run 04-model-router-middleware.py
uv run 05-automode-middleware.py
```

Example output:

```text
+------------------------------------------+
| Latency: 00:00:01.234 (HH:MM:SS.mmm)     |
+------------------------------------------+
```

## Configuration

Each script is configured by editing its own constants:

- **Classifier model and endpoint**: `base_url` and `model` in the `TypeSafeClassifier(...)` call. The API key is a placeholder (`"ollama"`) because Ollama does not require one.
- **Input and questions**: `QUESTIONS`, `STATE`, or `TICKET` (02 and 03), or the inline `"state"` and `"questions"` in 01.
- **Routing models** (04): the `choices` passed to `ModelRouterMiddleware`, each with a `model` and `criteria`.
- **Tasks** (04 and 05): the `TASKS` list.
- **Gated tools** (05): the `tools` list passed to `AutoModeMiddleware`.
- **Urgency threshold** (01): the `0.8` comparison at the bottom of the script.

## Helpers (`utils.py`)

- `format_box(text, width=100)`: wraps text and draws it in an ASCII border. It uses `wcwidth` so emojis and wide Unicode characters align correctly.
- `format_time(start_time, end_time)`: formats the elapsed time between two `datetime` values as `HH:MM:SS.mmm`.

## Project Structure

```text
.
├── .env                            # Local environment variables (not committed)
├── .gitignore                      # Ignores virtual environments, caches, and local files
├── .python-version                 # Python version used by uv
├── 01-hello-jev.py                 # Basic typed classification and routing
├── 02-three-primitives.py          # Choice, Noul, and Score questions
├── 03-messages-and-states.py       # Policy and conversation state
├── 04-model-router-middleware.py   # ModelRouterMiddleware agent
├── 05-automode-middleware.py       # AutoModeMiddleware tool gating
├── README.md                       # Setup, usage, and project overview
├── pyproject.toml                  # Project metadata, dependencies, and tool settings
├── utils.py                        # Terminal box formatting and elapsed-time helpers
└── uv.lock                         # Locked dependency versions
```

## Dependencies

Declared in `pyproject.toml`: `langchain[mcp]`, `langchain-core`, `langchain-ollama`, `langchain-typesafe`, `langgraph`, `mcp[cli]`, `httpx`, `markdownify`, `pyyaml`, and `wcwidth`. Development and test groups add `isort`, `pytest` (with asyncio, cov, mock, socket, and timeout plugins), and `ruff`.

## Notes

- Classification quality and latency depend on the local model you choose.
- Example 05 deliberately uses a naive system prompt so the model follows the injected note. Whether the middleware blocks the deletion depends on the classifier, not the agent's model.
