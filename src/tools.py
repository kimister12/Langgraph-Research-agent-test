"""
Research tools integrated with the LangGraph Research Assistant Agent.

Provides three complementary information-gathering tools:
1. `web_search`: Live DuckDuckGo web search with automatic Wikipedia API fallback.
2. `retrieve_local_documents`: Section-aware BM25 lexical search over `knowledge_base/`.
3. `arxiv_paper_search`: Live academic literature lookup via the public ArXiv API.

Also includes runtime fault-injection support (`set_simulate_web_error`) so
evaluators can deterministically verify graceful error handling in live demos
and automated tests.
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
    """Custom exception raised when an external tool fails or times out."""


# Runtime toggle used by the UI/CLI demo & unit tests to simulate an API outage
_SIMULATE_WEB_SEARCH_OUTAGE: bool = False

# Standard English stopwords filtered out during BM25 lexical retrieval
_STOPWORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "how", "in", "into", "is", "it", "of", "on", "or", "that",
    "the", "their", "this", "to", "use", "using", "what", "when", "where",
    "which", "who", "why", "with", "about", "between",
}


def set_simulate_web_error(enabled: bool) -> None:
    """Enable or disable simulated `web_search` gateway timeout for testing."""
    global _SIMULATE_WEB_SEARCH_OUTAGE
    _SIMULATE_WEB_SEARCH_OUTAGE = bool(enabled)


def get_simulate_web_error() -> bool:
    """Return current state of the simulated `web_search` outage toggle."""
    return _SIMULATE_WEB_SEARCH_OUTAGE


# ==============================================================================
# Helper Functions for Document Chunking & BM25 Scoring
# ==============================================================================

def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with stopword removal."""
    tokens = re.findall(r"[a-z0-9][a-z0-9\-]*", text.lower())
    return [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]


def _load_knowledge_base_chunks(kb_dir: Path = KNOWLEDGE_BASE_DIR) -> list[dict[str, Any]]:
    """
    Parse `.md` and `.txt` files inside `knowledge_base/` into section-level
    chunks while preserving document title and metadata headers.
    """
    if not kb_dir.exists():
        return []

    chunks: list[dict[str, Any]] = []
    files = sorted(list(kb_dir.glob("*.md")) + list(kb_dir.glob("*.txt")))

    for file_path in files:
        try:
            raw_text = file_path.read_text(encoding="utf-8")
        except OSError:
            continue

        if not raw_text.strip():
            continue

        # Extract top-level H1 title if available
        title_match = re.search(r"^#\s+(.+)$", raw_text, flags=re.MULTILINE)
        doc_title = title_match.group(1).strip() if title_match else file_path.stem.replace("_", " ").title()

        # Extract Document ID if present
        doc_id_match = re.search(r"\*\*Document ID:\*\*\s*([^\n]+)", raw_text)
        doc_id = doc_id_match.group(1).strip() if doc_id_match else file_path.stem

        # Split by H2 headings (`## `) to keep chunks topically coherent
        sections = re.split(r"(?=^##\s+)", raw_text, flags=re.MULTILINE)
        for sec in sections:
            cleaned = sec.strip()
            if len(cleaned) < 40:
                continue

            sec_heading_match = re.search(r"^##\s+(.+)$", cleaned, flags=re.MULTILINE)
            section_title = sec_heading_match.group(1).strip() if sec_heading_match else "Overview"

            chunks.append(
                {
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "section_title": section_title,
                    "file_name": file_path.name,
                    "reference_uri": f"knowledge_base/{file_path.name}#{section_title}",
                    "content": cleaned,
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
    """Rank document chunks against `query` using Okapi BM25 + heading boost."""
    query_tokens = _tokenize(query)
    if not query_tokens or not chunks:
        return []

    tokenized_docs = [_tokenize(f"{c['doc_title']} {c['section_title']} {c['content']}") for c in chunks]
    num_docs = len(tokenized_docs)
    avg_dl = sum(len(d) for d in tokenized_docs) / max(1, num_docs)

    # Compute document frequencies
    doc_freq: Counter[str] = Counter()
    for doc_tokens in tokenized_docs:
        for unique_tok in set(doc_tokens):
            doc_freq[unique_tok] += 1

    scored: list[tuple[float, dict[str, Any]]] = []
    for idx, doc_tokens in enumerate(tokenized_docs):
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        score = 0.0

        for q_tok in query_tokens:
            if tf[q_tok] == 0:
                continue
            df = doc_freq[q_tok]
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            numerator = tf[q_tok] * (k1 + 1.0)
            denominator = tf[q_tok] + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
            score += idf * (numerator / denominator)

        # Boost exact matches in document or section headings
        heading_tokens = set(_tokenize(f"{chunks[idx]['doc_title']} {chunks[idx]['section_title']}"))
        overlap = heading_tokens.intersection(query_tokens)
        if overlap:
            score += 0.65 * len(overlap)

        if score > 0:
            scored.append((round(score, 3), chunks[idx]))

    scored.sort(key=lambda item: item[0], reverse=True)
    results = []
    for score, chunk in scored[:top_k]:
        excerpt = re.sub(r"\s+", " ", chunk["content"]).strip()
        if len(excerpt) > 650:
            excerpt = excerpt[:647] + "..."
        results.append(
            {
                "title": f"{chunk['doc_title']} — {chunk['section_title']} ({chunk['doc_id']})",
                "url": chunk["reference_uri"],
                "snippet": excerpt,
                "relevance_score": score,
                "source_type": "Local Knowledge Base",
            }
        )
    return results


# ==============================================================================
# Fallback Wikipedia Search (if DuckDuckGo is rate-limited)
# ==============================================================================

def _wikipedia_fallback_search(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """Query Wikipedia's public OpenSearch/Query API as a zero-key fallback."""
    endpoint = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": max_results,
        "format": "json",
        "utf8": 1,
    }
    headers = {"User-Agent": "SuDuAIResearchAssistant/1.0 (Academic Internship Assessment)"}
    resp = requests.get(endpoint, params=params, headers=headers, timeout=8)
    resp.raise_for_status()
    data = resp.json()

    results: list[dict[str, Any]] = []
    for item in data.get("query", {}).get("search", []):
        title = item.get("title", "Wikipedia Article")
        raw_snippet = item.get("snippet", "")
        clean_snippet = re.sub(r"<[^>]+>", "", raw_snippet).strip()
        page_url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
        results.append(
            {
                "title": f"{title} (Wikipedia)",
                "url": page_url,
                "snippet": clean_snippet,
                "source_type": "Web Search (Wikipedia Fallback)",
            }
        )
    return results


# ==============================================================================
# LangChain / LangGraph Tool Definitions
# ==============================================================================

@tool
def web_search(query: str, max_results: int = 4) -> str:
    """
    Search the live web for recent industry news, technical concepts, statistics,
    and general factual information.

    Args:
        query: Specific search phrase (3 to 12 words recommended).
        max_results: Number of search results to return (1 to 6).
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise ValueError("Search query cannot be empty.")

    # Deterministic error trigger for demonstrating graceful error handling
    if _SIMULATE_WEB_SEARCH_OUTAGE or "[simulate_error]" in cleaned_query.lower():
        raise ToolExecutionError(
            "GatewayTimeoutError (HTTP 504): Live web search provider timed out after 8.0s. "
            "Fallback recommendation: query `retrieve_local_documents` or `arxiv_paper_search`."
        )

    max_results = max(1, min(6, int(max_results)))
    results: list[dict[str, Any]] = []

    # 1. Primary: DuckDuckGo Search (`ddgs`)
    ddg_error: str | None = None
    try:
        from ddgs import DDGS

        raw_hits = list(DDGS().text(cleaned_query, max_results=max_results))
        for hit in raw_hits:
            title = (hit.get("title") or "Untitled Web Page").strip()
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
    except Exception as exc:  # pragma: no cover - network dependent
        ddg_error = str(exc)

    # 2. Secondary Fallback: Wikipedia REST API if DuckDuckGo returned nothing
    if not results:
        try:
            results = _wikipedia_fallback_search(cleaned_query, max_results=max_results)
        except Exception as wiki_exc:
            raise ToolExecutionError(
                f"Web search unavailable (Primary error: {ddg_error}; Fallback error: {wiki_exc})."
            ) from wiki_exc

    payload = {
        "tool": "web_search",
        "query": cleaned_query,
        "result_count": len(results),
        "results": results,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


@tool
def retrieve_local_documents(query: str, top_k: int = 3) -> str:
    """
    Retrieve verified internal research briefs and technical notes from the local
    knowledge base (`knowledge_base/`). Covers Agentic AI & LangGraph patterns,
    Enterprise RAG & citation grounding, Malaysia/ASEAN AI ecosystem & NAIO, and
    LLM latency/cost optimization.

    Args:
        query: Keywords or research question to match against internal documents.
        top_k: Maximum number of relevant document sections to return (1 to 5).
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise ValueError("Document retrieval query cannot be empty.")

    top_k = max(1, min(5, int(top_k)))
    chunks = _load_knowledge_base_chunks()
    if not chunks:
        raise ToolExecutionError(
            "Knowledge base directory is empty or unreadable at `knowledge_base/`."
        )

    ranked = _rank_chunks_bm25(cleaned_query, chunks, top_k=top_k)
    payload = {
        "tool": "retrieve_local_documents",
        "query": cleaned_query,
        "result_count": len(ranked),
        "results": ranked,
        "note": (
            "No matching internal sections found for this query; try broader keywords or `web_search`."
            if not ranked
            else "Retrieved internal knowledge base sections ranked by BM25 relevance."
        ),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _openalex_academic_fallback(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """
    Query OpenAlex's public scholarly API (`api.openalex.org`) as a zero-key
    academic fallback when `export.arxiv.org` rate-limits or returns HTTP 403.
    """
    resp = requests.get(
        "https://api.openalex.org/works",
        params={"search": query, "per-page": max_results},
        headers={"User-Agent": "LangGraphResearchAssistant/1.0"},
        timeout=10,
    )
    resp.raise_for_status()
    works = resp.json().get("results", [])

    results: list[dict[str, Any]] = []
    for w in works:
        title = (w.get("display_name") or w.get("title") or "Untitled Academic Paper").strip()
        pub_year = str(w.get("publication_year") or "")
        url = (
            w.get("primary_location", {}).get("landing_page_url")
            or w.get("doi")
            or w.get("id")
            or ""
        ).strip()
        authorships = w.get("authorships") or []
        authors = [
            a.get("author", {}).get("display_name", "")
            for a in authorships[:3]
            if a.get("author", {}).get("display_name")
        ]
        author_str = ", ".join(authors)
        if len(authorships) > 3:
            author_str += " et al."

        # Reconstruct abstract from OpenAlex inverted index if available
        inv_abs = w.get("abstract_inverted_index") or {}
        abstract_text = ""
        if isinstance(inv_abs, dict) and inv_abs:
            pos_to_word: dict[int, str] = {}
            for word, positions in inv_abs.items():
                for pos in positions:
                    pos_to_word[pos] = word
            ordered_words = [pos_to_word[k] for k in sorted(pos_to_word.keys())]
            abstract_text = " ".join(ordered_words)
            if len(abstract_text) > 500:
                abstract_text = abstract_text[:497] + "..."

        snippet = f"Authors: {author_str or 'Academic Authors'}."
        if abstract_text:
            snippet += f" Abstract: {abstract_text}"

        results.append(
            {
                "title": f"{title} ({pub_year})" if pub_year else title,
                "url": url,
                "authors": author_str,
                "snippet": snippet,
                "source_type": "Academic Paper (OpenAlex/ArXiv)",
            }
        )
    return results


@tool
def arxiv_paper_search(query: str, max_results: int = 3) -> str:
    """
    Search ArXiv for peer-reviewed preprints and academic computer science / AI
    research papers, returning paper titles, authors, publication dates, abstracts,
    and canonical URLs.

    Args:
        query: Academic topic or technical keywords (e.g., 'ReAct language agents', 'RAG evaluation').
        max_results: Number of academic papers to fetch (1 to 5).
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise ValueError("ArXiv query cannot be empty.")

    max_results = max(1, min(5, int(max_results)))
    endpoint = "https://export.arxiv.org/api/query"
    params = {
        "search_query": f"all:{cleaned_query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    results: list[dict[str, Any]] = []
    arxiv_err: Exception | None = None

    try:
        response = requests.get(
            endpoint,
            params=params,
            headers={"User-Agent": "LangGraphResearchAssistant/1.0"},
            timeout=10,
        )
        response.raise_for_status()
        root = ET.fromstring(response.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}

        for entry in root.findall("atom:entry", ns):
            raw_title = entry.findtext("atom:title", default="Untitled Paper", namespaces=ns)
            title = re.sub(r"\s+", " ", raw_title).strip()

            raw_summary = entry.findtext("atom:summary", default="", namespaces=ns)
            summary = re.sub(r"\s+", " ", raw_summary).strip()
            if len(summary) > 550:
                summary = summary[:547] + "..."

            published = entry.findtext("atom:published", default="", namespaces=ns)[:10]
            paper_url = entry.findtext("atom:id", default="", namespaces=ns).strip()

            authors = [
                author.findtext("atom:name", default="", namespaces=ns).strip()
                for author in entry.findall("atom:author", ns)
            ]
            author_str = ", ".join(a for a in authors[:3] if a)
            if len(authors) > 3:
                author_str += " et al."

            results.append(
                {
                    "title": f"{title} ({published})" if published else title,
                    "url": paper_url,
                    "authors": author_str,
                    "snippet": f"Authors: {author_str}. Abstract: {summary}",
                    "source_type": "ArXiv Academic Paper",
                }
            )
    except Exception as exc:
        arxiv_err = exc

    # Seamless fallback to OpenAlex scholarly index if ArXiv returns 403/timeout
    if not results:
        try:
            results = _openalex_academic_fallback(cleaned_query, max_results=max_results)
        except Exception as fallback_exc:
            raise ToolExecutionError(
                f"Academic paper search failed (ArXiv: {arxiv_err}; OpenAlex: {fallback_exc})"
            ) from fallback_exc

    payload = {
        "tool": "arxiv_paper_search",
        "query": cleaned_query,
        "result_count": len(results),
        "results": results,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


# Export canonical tool registry
RESEARCH_TOOLS = [web_search, retrieve_local_documents, arxiv_paper_search]
TOOLS_BY_NAME = {t.name: t for t in RESEARCH_TOOLS}
