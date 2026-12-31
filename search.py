import json
from pathlib import Path

import numpy as np
from google import genai

MODEL = "gemini-embedding-2"
VECTORS_PATH = Path(__file__).parent / "vectors.npy"
CHUNKS_PATH = Path(__file__).parent / "chunks.json"


def main() -> None:
    if not VECTORS_PATH.is_file() or not CHUNKS_PATH.is_file():
        print("Run embed.py first to create vectors.npy and chunks.json.")
        return

    matrix = np.load(VECTORS_PATH)
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    if len(chunks) != matrix.shape[0]:
        print(
            f"chunks.json has {len(chunks)} chunks but vectors.npy has "
            f"{matrix.shape[0]} rows. Run embed.py again."
        )
        return

    question = input("Question: ").strip()
    if not question:
        print("No question given.")
        return

    client = genai.Client()
    query = f"task: search result | query: {question}"
    response = client.models.embed_content(model=MODEL, contents=query)
    embeddings = response.embeddings
    values = embeddings[0].values if embeddings else None
    if not values:
        print("No embedding returned for the question.")
        return

    query_vector = np.array(values, dtype=np.float32)

    dots = matrix @ query_vector
    lengths = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
    scores = np.divide(dots, lengths, out=np.zeros_like(lengths), where=lengths != 0)

    top = np.argsort(scores)[::-1][:3]
    for rank, idx in enumerate(top, start=1):
        chunk = chunks[idx]
        heading = chunk["heading"] or "none"
        print(f"{rank}. score={scores[idx]:.4f} | {chunk['source']} | {heading}")


if __name__ == "__main__":
    main()
