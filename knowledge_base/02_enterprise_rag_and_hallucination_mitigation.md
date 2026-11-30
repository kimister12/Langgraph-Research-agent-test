# Enterprise RAG, Hybrid Retrieval, and Hallucination Mitigation

**Document ID:** KB-2026-002  
**Category:** Information Retrieval & Grounding  
**Author:** Applied NLP & Knowledge Engineering Team  
**Last Updated:** 2026-11-02  

## 1. Overview of Grounded Research Systems
Retrieval-Augmented Generation (RAG) grounds Large Language Model outputs in verifiable external evidence, reducing factual hallucinations and enabling up-to-date domain reasoning without costly model fine-tuning. In research-grade assistants, naive single-shot dense vector search is rarely sufficient; **Agentic RAG** combines query decomposition, multi-source retrieval, relevance filtering, and explicit citation verification.

## 2. Lexical (BM25 / TF-IDF) vs. Dense Semantic Retrieval
Enterprise retrieval benchmarks consistently demonstrate complementary strengths between lexical and dense retrieval:
- **Lexical Scoring (BM25 / TF-IDF):** Excels at exact terminology matching—acronyms, regulatory codes, product names (e.g., `SqliteSaver`, `NAIO`, `PDPA 2024`), version numbers, and named entities.
- **Dense Embeddings:** Captures semantic paraphrases and conceptual similarity even when surface vocabulary differs.
- **Hybrid Retrieval:** Combining lexical term-frequency inverse-document-frequency (TF-IDF / BM25) weighting with section-aware chunking yields 14%–22% higher Recall@5 on technical documentation compared to single-modality retrieval alone.

## 3. Chunking Strategies for Technical Documents
Document structure strongly affects retrieval precision:
- **Markdown Heading-Aware Chunking:** Splitting documents along semantic section headers (`##`) preserves topical coherence and enables precise section-level citations (e.g., citing *KB-2026-002, Section 3*).
- **Context Window Overlap:** Maintaining metadata headers (Document Title, Document ID, Category) on every retrieved chunk prevents "orphaned context" where pronouns or acronyms lose their referent.

## 4. Citation Grounding and Hallucination Mitigation
To ensure trustworthy answers in research assistants, four architectural safeguards are recommended:
1. **Structured Source Registry in State:** Rather than relying solely on raw tool text buried in message history, extract structured source objects (`title`, `source_type`, `url_or_path`, `snippet`) into a dedicated state field (`sources`) as tools execute.
2. **Inline Numbered Attribution:** Prompt the synthesizer node to map every factual claim to numbered references (`[1]`, `[2]`) corresponding strictly to registered state sources.
3. **Abstention over Fabrication:** Explicitly instruct the responder to state when specific metrics or facts were not found in retrieved sources rather than extrapolating from parametric memory.
4. **Graceful Tool Degradation:** When an external search provider experiences downtime or rate-limiting, return a structured diagnostic `ToolMessage` so the agent transparently pivots to secondary knowledge sources and discloses any coverage limitations.
