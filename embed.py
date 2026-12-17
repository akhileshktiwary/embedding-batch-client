import argparse
import os
import time
from pathlib import Path

from langchain_google_vertexai import VertexAIEmbeddings


def batches(items: list[str], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed a text file in bounded batches.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 250:
        parser.error("--batch-size must be between 1 and 250")
    if not os.environ.get("GOOGLE_CLOUD_PROJECT"):
        parser.error("Set GOOGLE_CLOUD_PROJECT before using Vertex AI")

    texts = [line.strip() for line in args.input.read_text(encoding="utf-8").splitlines()]
    texts = [text for text in texts if text]
    if not texts:
        parser.error("The input file has no non-empty lines")

    embeddings = VertexAIEmbeddings(
        model_name=os.getenv("GOOGLE_EMBEDDING_MODEL", "text-embedding-005"),
        project=os.environ["GOOGLE_CLOUD_PROJECT"],
        location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
    )
    started = time.perf_counter()
    requests = 0
    dimensions = 0
    for batch in batches(texts, args.batch_size):
        vectors = embeddings.embed_documents(batch)
        requests += 1
        if vectors:
            dimensions = len(vectors[0])

    elapsed = time.perf_counter() - started
    print(f"texts={len(texts)}")
    print(f"batches={requests}")
    print(f"dimensions={dimensions}")
    print(f"elapsed_seconds={elapsed:.3f}")
    print(f"texts_per_second={len(texts) / elapsed:.2f}" if elapsed else "texts_per_second=inf")


if __name__ == "__main__":
    main()
