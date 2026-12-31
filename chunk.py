import re
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")


def chunk_markdown(text: str, source: str) -> list[dict]:
    """Return one chunk per heading section.

    Each chunk: {"source": ..., "heading": ..., "text": ...}
    """
    chunks: list[dict] = []
    path: list[tuple[int, str]] = []
    body_lines: list[str] = []
    fence: str | None = None

    def flush() -> None:
        body = "\n".join(body_lines).strip()
        if body:
            heading = " > ".join(title for _, title in path)
            chunks.append({"source": source, "heading": heading, "text": body})

    for line in text.splitlines():
        stripped = line.lstrip()
        if fence is not None:
            if stripped.startswith(fence):
                fence = None
            body_lines.append(line)
            continue
        if stripped.startswith("```") or stripped.startswith("~~~"):
            fence = stripped[:3]
            body_lines.append(line)
            continue
        match = HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, match.group(2).strip()))
            body_lines = []
        else:
            body_lines.append(line)
    flush()
    return chunks


if __name__ == "__main__":
    for path in sorted(Path("notes").glob("*.md")):
        for chunk in chunk_markdown(path.read_text(encoding="utf-8"), path.name):
            print(
                f"--- {chunk['source']} | {chunk['heading']} | {len(chunk['text'])} chars ---"
            )
            print(chunk["text"])
