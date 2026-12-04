# Typesafe Classification with Ollama

A small project for experimenting with structured, typed classification of free-text input using a local model served by [Ollama](https://ollama.com/). The example in `main.py` takes an incident report, asks three typed questions about it, and acts on the result.

## What the Example Does

`main.py` sends this message to a `TypeSafeClassifier`:

> The deploy failed twice and customers are seeing 500s. Can someone look now?

and asks three questions about it:

| Question   | Type     | Purpose                                                               |
| ---------- | -------- | --------------------------------------------------------------------- |
| `urgent`   | `Noul`   | Does this need attention right now?                                   |
| `team`     | `Choice` | Which team should pick it up (`infra` or `billing`)?                  |
| `severity` | `Score`  | How severe is the impact (cosmetic, degraded, full outage)?           |

It then prints the latency, the answers, and a routing action: if the `urgent` value is above `0.8` it pages the on-call engineer, otherwise it opens a regular support ticket.

## Requirements and Setup

- Python 3.14 (`requires-python = ">=3.14,<3.15"`; see `.python-version`; `uv` installs it automatically)
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [Ollama](https://ollama.com/) running locally on `http://localhost:11434` with the model referenced in `main.py` pulled

Install the dependencies from the repository root:

```bash
uv sync
```

Environment variables are loaded from a `.env` file via `python-dotenv` (`load_dotenv()`). The `.env` file is local and should not be committed.

## Run

Make sure the Ollama service is running, then:

```bash
uv run main.py
```

Example output is printed as bordered boxes:

```text
+------------------------------------------+
| Latency: 00:00:01.234 (HH:MM:SS.mmm)     |
+------------------------------------------+
```

followed by the `Urgent`, `Team` (with confidence), `Severity`, and `Action` boxes.

## Configuration

Everything is configured in `main.py`:

- **Model and endpoint**: change `base_url` and `model` in the `TypeSafeClassifier(...)` call. The API key is a placeholder (`"ollama"`) because Ollama does not require one.
- **Input text**: edit the `"state"` string passed to `classifier.invoke(...)`.
- **Questions**: add, remove, or edit entries under `"questions"`, and read the matching results from `response.nouls`, `response.choices`, or `response.scores`.
- **Urgency threshold**: change the `0.8` comparison at the bottom of the script.

## Helpers (`utils.py`)

- `format_box(text, width=100)`: wraps text and draws it in an ASCII border. It uses `wcwidth` so emojis and wide Unicode characters align correctly.
- `format_time(start_time, end_time)`: formats the elapsed time between two `datetime` values as `HH:MM:SS.mmm`.

## Project Structure

```text
.
├── .env             # Local environment variables (not committed)
├── .gitignore       # Ignores virtual environments, caches, and local files
├── .python-version  # Python version used by uv
├── README.md        # Setup, usage, and project overview
├── main.py          # Typed classification example against a local Ollama model
├── pyproject.toml   # Project metadata, dependencies, and tool settings
├── utils.py         # Terminal box formatting and elapsed-time helpers
└── uv.lock          # Locked dependency versions
```

## Dependencies

Declared in `pyproject.toml`: `langchain[mcp]`, `langchain-core`, `langchain-ollama`, `langchain-typesafe`, `langgraph`, `mcp[cli]`, `httpx`, `markdownify`, `pyyaml`, and `wcwidth`. Development and test groups add `isort`, `pytest` (with asyncio, cov, mock, socket, and timeout plugins), and `ruff`.

## Notes

- Classification quality and latency depend on the local model you choose.
