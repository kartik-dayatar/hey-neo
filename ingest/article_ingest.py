import argparse
import re
import sys
import uuid
from urllib.parse import urlparse

import ollama
import requests
from bs4 import BeautifulSoup
from qdrant_client import QdrantClient, models
from qdrant_client.models import Distance, PointStruct

COLLECTION_NAME = "Similarity_search"
QDRANT_URL = "http://localhost:6333"
EMBED_MODEL = "mxbai-embed-large:latest"
VECTOR_SIZE = 1024

_SCRAPE_TIMEOUT = 15
_SCRAPE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}


def scrape_article(url: str) -> tuple[str, list[dict]]:
    """Fetch a web page and extract its title and sectioned text using BeautifulSoup.

    Returns (page_title, sections) where each section is
    {"section": <heading>, "text": <plain text>}.
    """
    resp = requests.get(
        url,
        headers=_SCRAPE_HEADERS,
        timeout=_SCRAPE_TIMEOUT,
        allow_redirects=True,
    )
    resp.raise_for_status()

    content_type = resp.headers.get("Content-Type", "")
    if "html" not in content_type.lower():
        raise ValueError(f"URL did not return HTML content (Content-Type: {content_type})")

    soup = BeautifulSoup(resp.text, "lxml")

    page_title = ""
    if soup.title and soup.title.string:
        page_title = soup.title.string.strip()

    # Remove non-content elements
    for tag in soup.find_all(
        ["script", "style", "nav", "footer", "header", "aside", "iframe", "noscript", "form", "button", "svg"]
    ):
        tag.decompose()

    article = (
        soup.find("article")
        or soup.find("main")
        or soup.find("div", {"role": "main"})
        or soup.find("div", class_=re.compile(r"(article|post|content|entry)", re.I))
    )
    target = article if article else soup.body
    if not target:
        raise ValueError("Could not find any readable body content on the page.")

    sections: list[dict] = []
    current_heading = page_title or urlparse(url).netloc
    buffer: list[str] = []

    for element in target.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "code", "blockquote", "td"]):
        text = " ".join(element.get_text(separator=" ", strip=True).split())
        if not text:
            continue

        if element.name in ("h1", "h2", "h3", "h4"):
            if buffer:
                sections.append({"section": current_heading, "text": " ".join(buffer)})
                buffer = []
            current_heading = text
        elif len(text) > 15:
            if element.name == "li":
                text = f"- {text}"
            buffer.append(text)

    if buffer:
        sections.append({"section": current_heading, "text": " ".join(buffer)})

    return page_title, sections


def split_into_chunks(text: str, max_words: int = 150, overlap: int = 35) -> list[str]:
    """Split text into overlapping word chunks."""
    words = text.split()
    if not words:
        return []

    step = max(1, max_words - overlap)
    result = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        result.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step
    return result


def ensure_collection(qdrant: QdrantClient, collection_name: str) -> None:
    """Create the Qdrant collection if it does not already exist."""
    if not qdrant.collection_exists(collection_name):
        qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def ingest_article(
    url: str,
    qdrant: QdrantClient,
    collection_name: str = COLLECTION_NAME,
    max_words: int = 150,
    overlap: int = 35,
) -> int:
    """Scrape an article URL, chunk it, embed chunks with Ollama, and upsert into Qdrant.

    Returns the number of chunks ingested.
    """
    print(f"Fetching: {url}")
    page_title, sections = scrape_article(url)
    if not sections:
        raise ValueError(f"No extractable text found at {url}")

    source_name = page_title or urlparse(url).netloc
    chunks_to_ingest: list[dict] = []

    for sec in sections:
        for chunk_text in split_into_chunks(sec["text"], max_words=max_words, overlap=overlap):
            chunks_to_ingest.append(
                {
                    "text": chunk_text,
                    "payload": {
                        "source": source_name,
                        "url": url,
                        "section": sec["section"],
                        "content": chunk_text,
                    },
                }
            )

    if not chunks_to_ingest:
        raise ValueError(f"Article produced 0 chunks after splitting: {url}")

    ensure_collection(qdrant, collection_name)

    points: list[PointStruct] = []
    for idx, item in enumerate(chunks_to_ingest):
        print(
            f"  [{idx + 1}/{len(chunks_to_ingest)}] words: {len(item['text'].split())}, "
            f"section: {item['payload']['section'][:60]}"
        )
        response = ollama.embeddings(model=EMBED_MODEL, prompt=item["text"])
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{url}#chunk-{idx}"))
        points.append(
            PointStruct(
                id=point_id,
                vector=response["embedding"],
                payload=item["payload"],
            )
        )

    qdrant.upsert(collection_name=collection_name, points=points, wait=True)
    print(f"Ingested {len(points)} chunks from '{source_name}' into '{collection_name}'.")
    return len(points)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scrape web articles with BeautifulSoup, chunk them, and ingest into Qdrant."
    )
    parser.add_argument("urls", nargs="*", help="One or more article URLs to ingest.")
    parser.add_argument("--collection", default=COLLECTION_NAME, help="Target Qdrant collection name.")
    parser.add_argument("--qdrant-url", default=QDRANT_URL, help="Qdrant server URL.")
    parser.add_argument("--max-words", type=int, default=150, help="Max words per chunk.")
    parser.add_argument("--overlap", type=int, default=35, help="Word overlap between chunks.")
    args = parser.parse_args()

    urls = args.urls
    if not urls:
        raw = input("Paste article URL(s) (space-separated): ").strip()
        if not raw:
            print("No URL provided. Exiting.")
            return 1
        urls = raw.split()

    qdrant = QdrantClient(url=args.qdrant_url)
    failed = 0
    for url in urls:
        try:
            ingest_article(
                url=url,
                qdrant=qdrant,
                collection_name=args.collection,
                max_words=args.max_words,
                overlap=args.overlap,
            )
        except Exception as exc:
            print(f"Error ingesting {url}: {exc}", file=sys.stderr)
            failed += 1

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
