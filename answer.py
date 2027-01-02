import httpx2
from google import genai
from google.genai import errors, types

import search

MODEL = "gemini-helium"
TIMEOUT_ERRORS = (httpx2.TimeoutException, TimeoutError)


def build_prompt(question: str, results: list[tuple[float, dict]]) -> str:
    notes = []
    for _, chunk in results:
        heading = chunk["heading"] or "none"
        notes.append(
            f"Source: {chunk['source']}\n"
            f"Heading: {heading}\n"
            f"Text:\n{chunk['text']}"
        )
    notes_text = "\n\n".join(notes)
    return (
        "Answer the question using only the notes below. "
        "If the notes do not cover the question, say so clearly. "
        "Name the sections (source and heading) you used.\n\n"
        f"Notes:\n{notes_text}\n\n"
        f"Question: {question}"
    )


def main() -> None:
    question = input("Question: ").strip()
    if not question:
        print("No question given.")
        return

    client = genai.Client(
        http_options=types.HttpOptions(timeout=30_000)  # 30 seconds, in ms
    )
    try:
        results = search.search(question, client=client)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(e)
        return

    if not results:
        print("No notes found.")
        return

    print("Retrieved sections:")
    for rank, (score, chunk) in enumerate(results, start=1):
        heading = chunk["heading"] or "none"
        print(f"{rank}. score={score:.4f} | {chunk['source']} | {heading}")
    print()

    prompt = build_prompt(question, results)
    try:
        response = client.models.generate_content(model=MODEL, contents=prompt)
    except errors.APIError as e:
        print(f"Gemini API error (status {e.code}): {e.message}")
        return
    except TIMEOUT_ERRORS:
        print("Gemini did not answer in time.")
        return
    except httpx2.TransportError as e:
        print(f"Could not reach Gemini: {e}")
        return

    if not response.text:
        print("No usable reply.")
        return
    print(response.text)


if __name__ == "__main__":
    main()
