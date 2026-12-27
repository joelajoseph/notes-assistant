from pathlib import Path

from google import genai
from google.genai import types

MODEL = "gemini-4-hydrogen"
NOTES_DIR = Path(__file__).parent / "notes"

client = genai.Client()


def list_notes() -> list[dict[str, str]]:
    """Return the title and filename of each note in the notes folder."""
    titles = []
    for path in sorted(NOTES_DIR.glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        first = lines[0].strip() if lines else ""
        if first.startswith("# "):
            title = first[2:].strip()
        else:
            title = path.stem
        titles.append({"filename": path.name, "title": title})
    return titles


TOOLS = {
    "list_notes": list_notes,
}

list_notes_decl = types.FunctionDeclaration(
    name="list_notes",
    description=(
        "Return the title and filename of each note the user has saved. "
        "Call this when the user asks what notes they have, or asks about "
        "their note list. This tool takes no inputs and changes nothing."
    ),
)

config = types.GenerateContentConfig(
    tools=[types.Tool(function_declarations=[list_notes_decl])]
)

prompts = [
    "What notes do I have?",
    "What is 2 + 2?",
    "What did I write about recursion?",
]

for prompt in prompts:
    # Conversation is now a list we add to
    contents = [types.Content(role="user", parts=[types.Part(text=prompt)])]

    response = client.models.generate_content(
        model=MODEL, contents=contents, config=config
    )

    if response.function_calls:
        reply = response.candidates[0].content if response.candidates else None
        if reply is None:
            print("No usable reply.")
            continue
        contents.append(reply)

        parts = []
        for call in response.function_calls:
            tool = TOOLS.get(call.name or "")
            if tool is None:
                output = {"error": f"Unknown tool: {call.name}"}
            else:
                output = {"result": tool(**(call.args or {}))}

            parts.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        id=call.id, name=call.name, response=output
                    )
                )
            )
        contents.append(types.Content(role="user", parts=parts))

        response = client.models.generate_content(
            model=MODEL, contents=contents, config=config
        )

    print(response.text)