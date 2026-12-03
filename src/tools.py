"""
Research tools used by the agent:
1. web_search - searches DuckDuckGo (falls back to Wikipedia if rate-limited)
2. retrieve_local_documents - searches markdown/txt files in knowledge_base/ using BM25
3. arxiv_paper_search - searches ArXiv papers (falls back to OpenAlex if blocked)
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import requests
from langchain_core.tools import tool

from src.config import KNOWLEDGE_BASE_DIR


class ToolExecutionError(RuntimeError):
    """Raised when a search tool fails or times out."""


# Toggle for testing error handling in the UI, CLI, and unit tests
_SIMULATE_WEB_SEARCH_OUTAGE: bool = False

# Common words skipped during local document keyword search
_STOPWORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "how", "in", "into", "is", "it", "of", "on", "or", "that",
    "the", "their", "this", "to", "use", "using", "what", "when", "where",
    "which", "who", "why", "with", "about", "between",
}


def set_simulate_web_error(enabled: bool) -> None:
    """Turn simulated web search timeout on or off."""
    global _SIMULATE_WEB_SEARCH_OUTAGE
    _SIMULATE_WEB_SEARCH_OUTAGE = bool(enabled)


def get_simulate_web_error() -> bool:
    """Check if simulated web search timeout is currently enabled."""
    return _SIMULATE_WEB_SEARCH_OUTAGE


# --- Local document search helpers (BM25) ---

def _tokenize(text: str) -> list[str]:
    """Split text into lowercase words and drop stopwords."""
    words = re.findall(r"[a-z0-9][a-z0-9\-]*", text.lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 1]


def _load_knowledge_base_chunks(kb_dir: Path = KNOWLEDGE_BASE_DIR) -> list[dict[str, Any]]:
    """Read all .md and .txt files in knowledge_base/ and split by ## headings."""
    if not kb_dir.exists():
        return []

    chunks: list[dict[str, Any]] = []
    files = sorted(list(kb_dir.glob("*.md")) + list(kb_dir.glob("*.txt")))

    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue

        if not text.strip():
            continue

        # Grab document title and optional Document ID
        title_match = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
        doc_title = title_match.group(1).strip() if title_match else path.stem.replace("_", " ").title()

        id_match = re.search(r"\*\*Document ID:\*\*\s*([^\n]+)", text)
        doc_id = id_match.group(1).strip() if id_match else path.stem

        # Split into sections by H2 headings so chunks stay focused
        sections = re.split(r"(?=^##\s+)", text, flags=re.MULTILINE)
        for sec in sections:
            body = sec.strip()
            if len(body) < 40:
                continue

            heading_match = re.search(r"^##\s+(.+)$", body, flags=re.MULTILINE)
            section_title = heading_match.group(1).strip() if heading_match else "Overview"

            chunks.append(
                {
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "section_title": section_title,
                    "file_name": path.name,
                    "reference_uri": f"knowledge_base/{path.name}#{section_title}",
                    "content": body,
                }
            )

    return chunks


def _rank_chunks_bm25(
    query: str,
    chunks: list[dict[str, Any]],
    top_k: int = 3,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    """Score and rank document sections using Okapi BM25 + a small boost for heading matches."""
    query_words = _tokenize(query)
    if not query_words or not chunks:
        return []

    doc_tokens_list = [_tokenize(f"{c['doc_title']} {c['section_title']} {c['content']}") for c in chunks]
    total_docs = len(doc_tokens_list)
    avg_len = sum(len(d) for d in doc_tokens_list) / max(1, total_docs)

    # Count how many chunks contain each word
    doc_freq: Counter[str] = Counter()
    for tokens in doc_tokens_list:
        for word in set(tokens):
            doc_freq[word] += 1

    scored: list[tuple[float, dict[str, Any]]] = []
    for i, tokens in enumerate(doc_tokens_list):
        tf = Counter(tokens)
        doc_len = len(tokens)
        score = 0.0

        for word in query_words:
            if tf[word] == 0:
                continue
            df = doc_freq[word]
            idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
            num = tf[word] * (k1 + 1.0)
            den = tf[word] + k1 * (1.0 - b + b * (doc_len / max(1.0, avg_len)))
            score += idf * (num / den)

        # Give a bonus if query words appear in the title or section heading
        heading_words = set(_tokenize(f"{chunks[i]['doc_title']} {chunks[i]['section_title']}"))
        matches = heading_words.intersection(query_words)
        if matches:
            score += 0.65 * len(matches)

        if score > 0:
            scored.append((round(score, 3), chunks[i]))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    results = []
    for score, chunk in scored[:top_k]:
        snippet = re.sub(r"\s+", " ", chunk["content"]).strip()
        if len(snippet) > 650:
            snippet = snippet[:647] + "..."
        results.append(
            {
                "title": f"{chunk['doc_title']} — {chunk['section_title']} ({chunk['doc_id']})",
                "url": chunk["reference_uri"],
                "snippet": snippet,
                "relevance_score": score,
                "source_type": "Local Knowledge Base",
            }
        )
    return results


# --- Fallback API helpers ---

def _wikipedia_fallback_search(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """Fallback to Wikipedia's public search API if DuckDuckGo fails."""
    resp = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": max_results,
            "format": "json",
            "utf8": 1,
        },
        headers={"User-Agent": "LangGraphResearchAssistant/1.0"},
        timeout=8,
    )
    resp.raise_for_status()
    data = resp.json()

    results: list[dict[str, Any]] = []
    for item in data.get("query", {}).get("search", []):
        title = item.get("title", "Wikipedia Article")
        snippet = re.sub(r"<[^>]+>", "", item.get("snippet", "")).strip()
        results.append(
            {
                "title": f"{title} (Wikipedia)",
                "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                "snippet": snippet,
                "source_type": "Web Search (Wikipedia)",
            }
        )
    return results


def _openalex_academic_fallback(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """Fallback to OpenAlex public paper search if ArXiv returns 403 or times out."""
    resp = requests.get(
        "https://api.openalex.org/works",
        params={"search": query, "per-page": max_results},
        headers={"User-Agent": "LangGraphResearchAssistant/1.0"},
        timeout=10,
    )
    resp.raise_for_status()
    works = resp.json().get("results", [])

    results: list[dict[str, Any]] = []
    for work in works:
        title = (work.get("display_name") or work.get("title") or "Untitled Paper").strip()
        year = str(work.get("publication_year") or "")
        url = (
            (work.get("primary_location") or {}).get("landing_page_url")
            or work.get("doi")
            or work.get("id")
            or ""
        ).strip()

        authorships = work.get("authorships") or []
        names = [
            a.get("author", {}).get("display_name", "")
            for a in authorships[:3]
            if a.get("author", {}).get("display_name")
        ]
        author_text = ", ".join(names) + (" et al." if len(authorships) > 3 else "")

        # OpenAlex stores abstracts as a word -> positions map, so rebuild it in order
        inv = work.get("abstract_inverted_index") or {}
        abstract = ""
        if isinstance(inv, dict) and inv:
            pos_map = {pos: word for word, positions in inv.items() for pos in positions}
            abstract = " ".join(pos_map[k] for k in sorted(pos_map.keys()))
            if len(abstract) > 500:
                abstract = abstract[:497] + "..."

        snippet = f"Authors: {author_text or 'Unknown'}."
        if abstract:
            snippet += f" Abstract: {abstract}"

        results.append(
            {
                "title": f"{title} ({year})" if year else title,
                "url": url,
                "authors": author_text,
                "snippet": snippet,
                "source_type": "Academic Paper (OpenAlex/ArXiv)",
            }
        )
    return results


# --- LangChain / LangGraph Tools ---

@tool
def web_search(query: str, max_results: int = 4) -> str:
    """
    Search the web for recent news, general facts, or technical info.

    Args:
        query: Search phrase (3 to 12 words works best).
        max_results: How many results to return (1 to 6).
    """
    clean_q = (query or "").strip()
    if not clean_q:
        raise ValueError("Search query cannot be empty.")

    # Used when testing error handling from the UI/CLI
    if _SIMULATE_WEB_SEARCH_OUTAGE or "[simulate_error]" in clean_q.lower():
        raise ToolExecutionError(
            "GatewayTimeoutError (HTTP 504): Web search timed out after 8.0s. "
            "Try retrieve_local_documents or arxiv_paper_search instead."
        )

    limit = max(1, min(6, int(max_results)))
    results: list[dict[str, Any]] = []
    ddg_err: str | None = None

    # Try DuckDuckGo first
    try:
        from ddgs import DDGS

        for hit in list(DDGS().text(clean_q, max_results=limit)):
            title = (hit.get("title") or "Untitled Page").strip()
            href = (hit.get("href") or hit.get("url") or "").strip()
            body = re.sub(r"\s+", " ", (hit.get("body") or "")).strip()
            if len(body) > 500:
                body = body[:497] + "..."
            if href:
                results.append(
                    {
                        "title": title,
                        "url": href,
                        "snippet": body,
                        "source_type": "Web Search",
                    }
                )
    except Exception as exc:
        ddg_err = str(exc)

    # Fall back to Wikipedia if DuckDuckGo returned nothing
    if not results:
        try:
            results = _wikipedia_fallback_search(clean_q, max_results=limit)
        except Exception as wiki_err:
            raise ToolExecutionError(
                f"Web search failed (DuckDuckGo: {ddg_err}; Wikipedia: {wiki_err})."
            ) from wiki_err

    return json.dumps(
        {
            "tool": "web_search",
            "query": clean_q,
            "result_count": len(results),
            "results": results,
        },
        ensure_ascii=False,
        indent=2,
    )


@tool
def retrieve_local_documents(query: str, top_k: int = 3) -> str:
    """
    Search local .md and .txt notes in the knowledge_base/ folder.
    Covers LangGraph, RAG, Malaysia AI / NAIO / PDPA, and LLM cost tips.

    Args:
        query: Keywords or question to search for in local files.
        top_k: Maximum number of matching sections to return (1 to 5).
    """
    clean_q = (query or "").strip()
    if not clean_q:
        raise ValueError("Document search query cannot be empty.")

    limit = max(1, min(5, int(top_k)))
    chunks = _load_knowledge_base_chunks()
    if not chunks:
        raise ToolExecutionError("No readable documents found in knowledge_base/.")

    matches = _rank_chunks_bm25(clean_q, chunks, top_k=limit)
    return json.dumps(
        {
            "tool": "retrieve_local_documents",
            "query": clean_q,
            "result_count": len(matches),
            "results": matches,
            "note": (
                "No matching local sections found; try broader keywords or web_search."
                if not matches
                else "Matched local document sections ranked by BM25."
            ),
        },
        ensure_ascii=False,
        indent=2,
    )


@tool
def arxiv_paper_search(query: str, max_results: int = 3) -> str:
    """
    Search ArXiv for academic AI / CS research papers and return titles,
    authors, publish dates, short abstracts, and links.

    Args:
        query: Academic topic or keywords (e.g. 'ReAct language agents').
        max_results: How many papers to return (1 to 5).
    """
    clean_q = (query or "").strip()
    if not clean_q:
        raise ValueError("ArXiv query cannot be empty.")

    limit = max(1, min(5, int(max_results)))
    results: list[dict[str, Any]] = []
    arxiv_err: Exception | None = None

    try:
        resp = requests.get(
            "https://export.arxiv.org/api/query",
            params={
                "search_query": f"all:{clean_q}",
                "start": 0,
                "max_results": limit,
                "sortBy": "relevance",
                "sortOrder": "descending",
            },
            headers={"User-Agent": "LangGraphResearchAssistant/1.0"},
            timeout=10,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}

        for entry in root.findall("atom:entry", ns):
            title = re.sub(r"\s+", " ", entry.findtext("atom:title", default="Untitled Paper", namespaces=ns)).strip()
            summary = re.sub(r"\s+", " ", entry.findtext("atom:summary", default="", namespaces=ns)).strip()
            if len(summary) > 550:
                summary = summary[:547] + "..."

            published = entry.findtext("atom:published", default="", namespaces=ns)[:10]
            link = entry.findtext("atom:id", default="", namespaces=ns).strip()

            authors = [
                a.findtext("atom:name", default="", namespaces=ns).strip()
                for a in entry.findall("atom:author", ns)
            ]
            author_text = ", ".join(a for a in authors[:3] if a)
            if len(authors) > 3:
                author_text += " et al."

            results.append(
                {
                    "title": f"{title} ({published})" if published else title,
                    "url": link,
                    "authors": author_text,
                    "snippet": f"Authors: {author_text}. Abstract: {summary}",
                    "source_type": "ArXiv Academic Paper",
                }
            )
    except Exception as exc:
        arxiv_err = exc

    # Fall back to OpenAlex if ArXiv blocks or times out
    if not results:
        try:
            results = _openalex_academic_fallback(clean_q, max_results=limit)
        except Exception as fallback_err:
            raise ToolExecutionError(
                f"Paper search failed (ArXiv: {arxiv_err}; OpenAlex: {fallback_err})"
            ) from fallback_err

    return json.dumps(
        {
            "tool": "arxiv_paper_search",
            "query": clean_q,
            "result_count": len(results),
            "results": results,
        },
        ensure_ascii=False,
        indent=2,
    )


RESEARCH_TOOLS = [web_search, retrieve_local_documents, arxiv_paper_search]
TOOLS_BY_NAME = {t.name: t for t in RESEARCH_TOOLS}
