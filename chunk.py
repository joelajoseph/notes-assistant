import re
from pathlib import Path

NOTES_DIR = Path(__file__).parent / "notes"
HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")


def chunk_markdown(text: str, source: str) -> list[dict]:
    """Return one chunk per heading section.

    Each chunk: {"source": ..., "heading": ..., "text": ...}
    """
    chunks: list[dict] = []
    path: list[tuple[int, str]] = []
    body_lines: list[str] = []
    fence: tuple[str, int] | None = None

    def flush() -> None:
        body = "\n".join(body_lines).strip()
        if body:
            heading = " > ".join(title for _, title in path)
            chunks.append({"source": source, "heading": heading, "text": body})

    for line in text.splitlines():
        stripped = line.lstrip(" \t")
        if fence is not None:
            fence_char, fence_len = fence
            rest = stripped.lstrip(fence_char)
            if len(stripped) - len(rest) >= fence_len and not rest.strip(" \t"):
                fence = None
            body_lines.append(line)
            continue
        fence_match = FENCE_OPEN_RE.match(line)
        if fence_match:
            marker, info = fence_match.groups()
            if not (marker[0] == "`" and "`" in info):
                fence = (marker[0], len(marker))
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
    if not NOTES_DIR.is_dir():
        print(f"Notes folder not found at {NOTES_DIR}. Create it and add .md files.")
        raise SystemExit(1)
    for path in sorted(NOTES_DIR.glob("*.md")):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            print(f"Warning: skipped {path.name} (not valid UTF-8).")
            continue
        for chunk in chunk_markdown(text, path.name):
            print(
                f"--- {chunk['source']} | {chunk['heading']} | {len(chunk['text'])} chars ---"
            )
            print(chunk["text"])
