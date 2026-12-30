# Notes Assistant

A small CLI assistant built with Python and the Gemini API that answers questions about local Markdown notes.

I built this as a learning project to understand **tool-use**, **function calling**, and the **basics of AI agents**—specifically how a model decides when to call Python functions, how tool outputs get fed back into the conversation, and how to handle multi-step loops and errors safely.

## How It Works

When you ask a question, `chat.py` runs a bounded tool-calling loop (`run_turn`) with up to **5 steps** per turn:

1. Sends the conversation history, a `system_instruction`, and the tool declarations to Gemini (`gemini-helium`).
2. If Gemini replies with plain text, prints the answer and saves it to the conversation history.
3. If Gemini requests one or more tool calls, prints each call (`call: name(args)`), runs the matching local Python function, and sends the results (or error message) back to Gemini for the next step.
4. If an API call fails, times out (30s limit), returns an unusable reply, or hits the 5-step limit, the failed turn is rolled back from history so the conversation stays clean.

## Tools

All three tools operate strictly on top-level `*.md` files inside `notes/` (subfolders are not scanned).

| Tool | Inputs | What it does |
| --- | --- | --- |
| `list_notes` | None | Returns the `filename` and `title` of each Markdown note in `notes/`. Uses the first `# ` heading as the title, or falls back to the filename stem. |
| `read_note` | `filename` (string) | Returns the full text of one note. Matches `filename` against top-level `*.md` files in `notes/` (preventing path traversal), and returns a clear message if the file isn't found or isn't valid UTF-8. |
| `search_notes` | `query` (string) | Performs a case-insensitive substring search across all notes and returns `matches` (each with `filename` and `line`) plus a `truncated` flag. Stops at **20 matches** and sets `truncated: true` if more exist. |

If a note file isn't valid UTF-8, `list_notes` and `search_notes` print a warning and skip it instead of aborting the scan.

## Setup

### 1. Create a virtual environment and install dependencies

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set your Gemini API key

The Gemini SDK reads `GEMINI_API_KEY` (or `GOOGLE_API_KEY`, if both are set) from your environment:

```bash
export GEMINI_API_KEY="your-api-key-here"
```

> `.env` is listed in `.gitignore`, but `chat.py` does not auto-load `.env` files—make sure the variable is exported in your shell.

### 3. Add your notes

Because `notes/` is gitignored, create it in the project root and add one or more UTF-8 `.md` files:

```bash
mkdir notes
```

If `notes/` does not exist when you run the script, it prints a warning and exits.

## Usage

```bash
python chat.py
```

Type a question at the `You:` prompt (for example, `"What notes do I have?"`, `"Search my notes for recursion"`, or `"Compare my notes on linked lists and graphs"`).

To exit, type `quit` or press `Ctrl+C` / `Ctrl+D`.

## Files

- `chat.py` — Tool functions, Gemini function declarations, tool-calling loop, and CLI REPL.
- `requirements.txt` — Python dependencies (`google-genai`, `httpx2`).
- `.gitignore` — Excludes `venv/`, `.venv/`, `.env` files, `__pycache__/`, `*.pyc`, `.DS_Store`, and `notes/`.
