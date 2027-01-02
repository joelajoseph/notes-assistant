# Notes Assistant

A small CLI assistant built with Python and the Gemini API that answers questions about local Markdown notes using both tool-calling and a basic RAG (retrieval-augmented generation) pipeline.

I built this as a learning project to understand tool-use, function calling, embeddings, semantic search, and the basics of AI agents. In **v2.0**, it adds a local Markdown chunking and embedding pipeline (`chunk.py`, `embed.py`, `search.py`, `answer.py`) and exposes semantic search as a tool inside `chat.py`.

## How It Works

### Interactive Chat (`chat.py`)

When you ask a question, `chat.py` runs a bounded tool-calling loop (`run_turn`) with up to 5 steps per turn:

1. Sends the conversation history, a `system_instruction`, and the tool declarations to Gemini (`gemini-helium`).
2. If Gemini replies with plain text, prints the answer and saves it to the conversation history.
3. If Gemini requests one or more tool calls, prints each call (`call: name(args)`), runs the matching local Python function, and sends the results (or error message) back to Gemini for the next step.
4. If an API call fails, times out (30s limit), returns an unusable reply, or hits the 5-step limit, the failed turn is rolled back from history so the conversation stays clean.

### RAG Pipeline (`chunk.py` → `embed.py` → `search.py` → `answer.py`)

1. `chunk.py` splits each top-level `.md` file in `notes/` by heading section, preserving the heading path (`" > ".join(...)`) while ignoring headings inside fenced code blocks.
2. `embed.py` embeds each chunk individually with `gemini-embedding-2` (using `title: <heading> | text: <text>`), retrying rate limits (`429`) and temporary server errors (`5xx`) with exponential backoff, and atomically replaces `vectors.npy` and `chunks.json`.
3. `search.py` embeds the question (`task: search result | query: <question>`), checks matrix shape and vector dimensions, and returns the top `TOP_K` (3) chunks ranked by cosine similarity.
4. `answer.py` calls `search.py`, prints the retrieved sections and scores, and asks `gemini-helium` to answer using only those chunks.

## Tools

`list_notes`, `read_note`, and `search_notes` read your top-level `*.md` files **live** from `notes/` (subfolders are not scanned). By contrast, `semantic_search` queries the **saved** vectors in `vectors.npy` and chunk data in `chunks.json`.

> **Important:** After adding, editing, or deleting notes, rerun `python embed.py` to rebuild `vectors.npy` and `chunks.json`. Until you do, `search_notes` and `read_note` will see your latest edits, while `semantic_search` (and `search.py` / `answer.py`) will continue searching the older saved index.

| Tool | Inputs | What it does |
| --- | --- | --- |
| `list_notes` | None | Reads `notes/` live and returns the `filename` and `title` of each Markdown note. Uses the first `# ` heading as the title, or falls back to the filename stem. |
| `read_note` | `filename` (string) | Reads `notes/` live and returns the full text of one note. Matches `filename` against top-level `*.md` files in `notes/` (preventing path traversal), and returns a clear message if the file isn't found or isn't valid UTF-8. |
| `search_notes` | `query` (string) | Reads `notes/` live and performs a case-insensitive exact substring search across all notes, returning `matches` (each with `filename` and `line`) plus a `truncated` flag. Stops at **20 matches** and sets `truncated: true` if more exist. |
| `semantic_search` | `query` (string) | Searches the saved `vectors.npy` / `chunks.json` index by meaning and returns the top **3** matching chunks (each with `source`, `heading`, and `text`). Always returns results even if unrelated, so the system prompt instructs the model to check relevance and cite both filename and heading. |

If a note file isn't valid UTF-8, `list_notes`, `search_notes`, `chunk.py`, and `embed.py` print a warning and skip it instead of aborting the scan.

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

### 3. Add your notes

Because `notes/` is gitignored, create it in the project root and add one or more UTF-8 `.md` files:

```bash
mkdir notes
```

If `notes/` does not exist when you run the scripts, they print a warning and exit.

### 4. Build the embedding index

Generate `vectors.npy` and `chunks.json` before using `semantic_search`, `search.py`, or `answer.py`:

```bash
python embed.py
```

Rerun this command whenever you edit your notes.

## Usage

### Interactive assistant (tool-calling + semantic search)

```bash
python chat.py
```

Type a question at the `You:` prompt (for example, `"What notes do I have?"`, `"Search my notes for recursion"`, or `"How do I remove a node from a tree?"`).

To exit, type `quit` or press `Ctrl+C` / `Ctrl+D`.

### Standalone RAG scripts

```bash
python chunk.py   # Preview how notes in notes/ are split into heading chunks
python embed.py   # Embed chunks into vectors.npy and save chunks.json
python search.py  # Ask a question and print the top 3 matching chunks and scores
python answer.py  # Retrieve the top 3 chunks and generate a grounded answer
```

## Files

- `chat.py` — Tool functions, Gemini function declarations, tool-calling loop, and CLI REPL.
- `chunk.py` — Heading-based, code-fence-aware Markdown chunker.
- `embed.py` — Generates embeddings with `gemini-embedding-2` (with `429`/`5xx` retries and atomic writes to `vectors.npy` and `chunks.json`).
- `search.py` — Loads the saved index, validates `k`, array shape, and embedding dimensions, and returns the top `TOP_K` chunks by cosine similarity.
- `answer.py` — One-shot RAG CLI that retrieves chunks via `search.py` and answers with `gemini-helium`.
- `requirements.txt` — Python dependencies (`google-genai`, `httpx2`, `numpy`).
- `.gitignore` — Excludes `venv/`, `.venv/`, `.env` files, `__pycache__/`, `*.pyc`, `.DS_Store`, `notes/`, `vectors.npy`, and `chunks.json`.
