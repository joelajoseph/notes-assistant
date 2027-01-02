import json
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types

from embed import get_embedding

VECTORS_PATH = Path(__file__).parent / "vectors.npy"
CHUNKS_PATH = Path(__file__).parent / "chunks.json"
TOP_K = 3


def search(
    question: str,
    k: int = TOP_K,
    client: genai.Client | None = None,
) -> list[tuple[float, dict]]:
    """Return up to k (score, chunk) pairs, best first."""
    if k < 0:
        raise ValueError("k must not be negative.")
    if k == 0:
        return []

    if not VECTORS_PATH.is_file() or not CHUNKS_PATH.is_file():
        raise FileNotFoundError(
            "Run embed.py first to create vectors.npy and chunks.json."
        )

    matrix = np.load(VECTORS_PATH)
    if matrix.ndim != 2:
        raise ValueError("vectors.npy must be a 2D array. Run embed.py again.")
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    if len(chunks) != matrix.shape[0]:
        raise ValueError(
            f"chunks.json has {len(chunks)} chunks but vectors.npy has "
            f"{matrix.shape[0]} rows. Run embed.py again."
        )
    if not chunks:
        return []

    if client is None:
        client = genai.Client(
            http_options=types.HttpOptions(timeout=30_000)  # 30 seconds, in ms
        )
    query = f"task: search result | query: {question}"
    values = get_embedding(client, query)
    query_vector = np.array(values, dtype=np.float32)
    if matrix.shape[1] != query_vector.shape[0]:
        raise ValueError(
            f"vectors.npy has {matrix.shape[1]} dimensions but the query "
            f"embedding has {query_vector.shape[0]}. Run embed.py again."
        )

    dots = matrix @ query_vector
    lengths = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
    scores = np.divide(dots, lengths, out=np.zeros_like(lengths), where=lengths != 0)

    top = np.argsort(scores)[::-1][:k]
    return [(float(scores[idx]), chunks[idx]) for idx in top]


def main() -> None:
    question = input("Question: ").strip()
    if not question:
        print("No question given.")
        return

    try:
        results = search(question)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(e)
        return

    for rank, (score, chunk) in enumerate(results, start=1):
        heading = chunk["heading"] or "none"
        print(f"{rank}. score={score:.4f} | {chunk['source']} | {heading}")


if __name__ == "__main__":
    main()
