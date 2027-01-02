import sys
from pathlib import Path

import httpx2
from google import genai
from google.genai import errors, types

from search import TOP_K, search

MODEL = "gemini-helium"
NOTES_DIR = Path(__file__).parent / "notes"
MAX_STEPS = 5
MAX_RESULTS = 20
TIMEOUT_ERRORS = (httpx2.TimeoutException, TimeoutError)
SYSTEM_INSTRUCTION = (
    "You are a helpful assistant for the user's Markdown notes. "
    "Use the available tools (list_notes, read_note, search_notes, semantic_search) to answer "
    "questions about what is in the user's notes. "
    "semantic_search always returns results, even unrelated ones, "
    "so check that a chunk answers the question before using it. "
    "Base claims about the user's notes on tool outputs—cite the note filename "
    "(and heading when using semantic_search) when referencing specific content, "
    "and say clearly if the notes do not "
    "contain the requested information."
)


def _ensure_notes_dir() -> None:
    if not NOTES_DIR.is_dir():
        raise FileNotFoundError(
            f"Notes folder not found at {NOTES_DIR}. Create it and add .md files."
        )


def list_notes() -> list[dict[str, str]]:
    """Return the title and filename of each note in the notes folder."""
    _ensure_notes_dir()
    titles = []
    for path in sorted(NOTES_DIR.glob("*.md")):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            print(f"Warning: skipped {path.name} (not valid UTF-8).")
            continue
        first = lines[0].strip() if lines else ""
        if first.startswith("# "):
            title = first[2:].strip()
        else:
            title = path.stem
        titles.append({"filename": path.name, "title": title})
    return titles


def read_note(filename: str) -> str:
    """Return the text of the note with this filename."""
    _ensure_notes_dir()
    for path in NOTES_DIR.glob("*.md"):
        if path.name == filename:
            try:
                return path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                return f"Could not read {filename}: file is not valid UTF-8."
    return f"No note named {filename}."


def search_notes(query: str) -> dict[str, object]:
    """Return lines that contain the query, and say if the list was cut off."""
    _ensure_notes_dir()
    needle = query.lower()
    matches = []
    truncated = False
    if needle:
        for path in sorted(NOTES_DIR.glob("*.md")):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                print(f"Warning: skipped {path.name} (not valid UTF-8).")
                continue
            for line in lines:
                if needle in line.lower():
                    if len(matches) >= MAX_RESULTS:
                        truncated = True
                        break
                    matches.append({"filename": path.name, "line": line.strip()})
            if truncated:
                break
    return {"matches": matches, "truncated": truncated}


def semantic_search(
    query: str,
    client: genai.Client | None = None,
) -> dict[str, object]:
    """Return the top chunks that are closest in meaning to the query."""
    if not query.strip():
        return {"results": []}
    results = []
    for _, chunk in search(query, k=TOP_K, client=client):
        results.append(
            {
                "source": chunk["source"],
                "heading": chunk["heading"] or "none",
                "text": chunk["text"],
            }
        )
    return {"results": results}


TOOLS = {
    "list_notes": list_notes,
    "read_note": read_note,
    "search_notes": search_notes,
    "semantic_search": semantic_search,
}

list_notes_decl = types.FunctionDeclaration(
    name="list_notes",
    description=(
        "Return the title and filename of each note the user has saved. "
        "Call this when the user asks what notes they have, or asks about "
        "their note list. This tool takes no inputs and changes nothing."
    ),
)

read_note_decl = types.FunctionDeclaration(
    name="read_note",
    description=(
        "Return the full text of one saved note. "
        "Call this to read a note or to answer questions about what it says. "
        "The filename must come from list_notes."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "filename": types.Schema(
                type=types.Type.STRING,
                description=(
                    "The note filename from list_notes, for example 'recursion.md'."
                ),
            ),
        },
        required=["filename"],
    ),
)

search_notes_decl = types.FunctionDeclaration(
    name="search_notes",
    description=(
        "Search all saved notes for an exact word or phrase and return the matching lines. "
        "The match ignores letter case. Use this to find exact words, a specific term, "
        "or which notes mention a word. To search by meaning instead, use semantic_search. "
        "The result has 'matches' (a list of filename and line) and 'truncated'. "
        f"The list stops at {MAX_RESULTS} matches. If 'truncated' is True, more matches "
        "exist; tell the user the list is partial or use a narrower query."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "query": types.Schema(
                type=types.Type.STRING,
                description="The exact word or phrase to look for, for example 'recursion'.",
            ),
        },
        required=["query"],
    ),
)

semantic_search_decl = types.FunctionDeclaration(
    name="semantic_search",
    description=(
        f"Find saved notes by meaning and return the top {TOP_K} matching chunks. "
        "Use this when the user asks about an idea or topic and you do not know "
        "the exact words in the notes, or when search_notes finds nothing. "
        "To find exact words or a specific term, use search_notes instead. "
        "Each result has 'source' (note filename), 'heading' (section path), and 'text'."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "query": types.Schema(
                type=types.Type.STRING,
                description=(
                    "The topic or question to search for by meaning, "
                    "for example 'how to remove a node from a tree'."
                ),
            ),
        },
        required=["query"],
    ),
)

config = types.GenerateContentConfig(
    system_instruction=SYSTEM_INSTRUCTION,
    tools=[
        types.Tool(
            function_declarations=[
                list_notes_decl,
                read_note_decl,
                search_notes_decl,
                semantic_search_decl,
            ]
        )
    ],
)


def run_turn(client: genai.Client, contents: list[types.Content]) -> bool:
    """Run the tool loop for one turn. Return True if it got a final answer."""
    for step in range(MAX_STEPS):
        try:
            response = client.models.generate_content(
                model=MODEL, contents=contents, config=config
            )
        except errors.APIError as e:
            print(f"Gemini API error (status {e.code}): {e.message}")
            return False
        except TIMEOUT_ERRORS:
            print("Gemini did not answer in time.")
            return False
        except httpx2.TransportError as e:
            print(f"Could not reach Gemini: {e}")
            return False

        reply = response.candidates[0].content if response.candidates else None

        if not response.function_calls:
            if reply is None or not response.text:
                print("No usable reply.")
                return False
            print(response.text)
            contents.append(reply)
            return True

        if reply is None:
            print("No usable reply.")
            return False
        contents.append(reply)

        parts = []
        for call in response.function_calls:
            print(f"call: {call.name}({call.args})")
            tool = TOOLS.get(call.name or "")
            if tool is None:
                output = {"error": f"Unknown tool: {call.name}"}
            else:
                try:
                    if call.name == "semantic_search":
                        output = {
                            "result": semantic_search(
                                **(call.args or {}), client=client
                            )
                        }
                    else:
                        output = {"result": tool(**(call.args or {}))}
                except Exception as e:
                    output = {"error": f"{type(e).__name__}: {e}"}

            parts.append(
                types.Part.from_function_response(
                    name=call.name or "", response=output, id=call.id
                )
            )
        contents.append(types.Content(role="user", parts=parts))

    print(f"Stopped after {MAX_STEPS} steps without a final answer.")
    return False


def main() -> None:
    if not NOTES_DIR.is_dir():
        print(
            f"Notes folder not found at {NOTES_DIR}. "
            "Create it and add .md files before running this assistant.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    client = genai.Client(
        http_options=types.HttpOptions(timeout=30_000)  # 30 seconds, in ms
    )
    contents: list[types.Content] = []

    try:
        while True:
            prompt = input("You: ").strip()
            if not prompt:
                continue
            if prompt.lower() == "quit":
                break

            start = len(contents)
            contents.append(types.Content(role="user", parts=[types.Part(text=prompt)]))
            if not run_turn(client, contents):
                del contents[start:]
    except (KeyboardInterrupt, EOFError):
        print("\nBye.")


if __name__ == "__main__":
    main()
