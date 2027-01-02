import json
import time
from pathlib import Path

import httpx2
import numpy as np
from google import genai
from google.genai import errors, types

from chunk import chunk_markdown

MODEL = "gemini-embedding-2"
NOTES_DIR = Path(__file__).parent / "notes"
VECTORS_PATH = Path(__file__).parent / "vectors.npy"
CHUNKS_PATH = Path(__file__).parent / "chunks.json"
MAX_RETRIES = 3
RETRY_DELAY = 2.0
TIMEOUT_ERRORS = (httpx2.TimeoutException, TimeoutError)


def get_embedding(client: genai.Client, text: str) -> list[float]:
    """Return the embedding for text. Retry when Gemini says rate limit (429)."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.embed_content(model=MODEL, contents=text)
        except errors.APIError as e:
            if e.code == 429 and attempt < MAX_RETRIES:
                wait = RETRY_DELAY * 2 ** (attempt - 1)
                print(
                    f"Rate limited. Waiting {wait:g}s before retry "
                    f"{attempt}/{MAX_RETRIES - 1}."
                )
                time.sleep(wait)
                continue
            if e.code == 429:
                raise RuntimeError("Gemini rate limit reached. Wait and try again.") from e
            raise RuntimeError(f"Gemini API error (status {e.code}): {e.message}") from e
        except TIMEOUT_ERRORS:
            raise RuntimeError("Gemini did not answer in time.") from None
        except httpx2.TransportError as e:
            raise RuntimeError(f"Could not reach Gemini: {e}") from e

        embeddings = response.embeddings
        values = embeddings[0].values if embeddings else None
        if not values:
            raise RuntimeError("No embedding returned for the text.")
        return list(values)
    raise RuntimeError("Gemini rate limit reached. Wait and try again.")


def main() -> None:
    chunks: list[dict] = []
    for path in sorted(NOTES_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        chunks.extend(chunk_markdown(text, path.name))

    if not chunks:
        print(f"No chunks found in {NOTES_DIR}. Add .md files and try again.")
        return

    client = genai.Client(
        http_options=types.HttpOptions(timeout=30_000)  # 30 seconds, in ms
    )
    vectors = []
    for i, chunk in enumerate(chunks, start=1):
        title = chunk["heading"] or "none"
        doc = f"title: {title} | text: {chunk['text']}"
        try:
            values = get_embedding(client, doc)
        except RuntimeError as e:
            print(f"Stopped at {i}/{len(chunks)}: {e}")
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
