import json
from pathlib import Path

import numpy as np
from google import genai

from chunk import chunk_markdown

MODEL = "gemini-embedding-2"
NOTES_DIR = Path(__file__).parent / "notes"
VECTORS_PATH = Path(__file__).parent / "vectors.npy"
CHUNKS_PATH = Path(__file__).parent / "chunks.json"


def main() -> None:
    chunks: list[dict] = []
    for path in sorted(NOTES_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        chunks.extend(chunk_markdown(text, path.name))

    if not chunks:
        print(f"No chunks found in {NOTES_DIR}. Add .md files and try again.")
        return

    client = genai.Client()
    vectors = []
    for i, chunk in enumerate(chunks, start=1):
        title = chunk["heading"] or "none"
        doc = f"title: {title} | text: {chunk['text']}"
        response = client.models.embed_content(model=MODEL, contents=doc)
        embeddings = response.embeddings
        values = embeddings[0].values if embeddings else None
        if not values:
            print(f"No embedding returned for {chunk['source']} | {title}.")
            return
        vectors.append(values)
        print(f"embedded {i}/{len(chunks)}: {chunk['source']} | {title}")

    array = np.array(vectors, dtype=np.float32)
    np.save(VECTORS_PATH, array)
    CHUNKS_PATH.write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Saved vectors with shape {array.shape} to {VECTORS_PATH.name}")
    print(f"Saved {len(chunks)} chunks to {CHUNKS_PATH.name}")


if __name__ == "__main__":
    main()
