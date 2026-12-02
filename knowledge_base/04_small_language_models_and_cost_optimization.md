# LLM Routing, Latency Optimization, and Production Agent Economics

**Document ID:** KB-2026-004  
**Category:** Production ML Engineering  
**Author:** AI Platform & Reliability Engineering  
**Last Updated:** 2026-10-29  

## 1. The Multi-Step Latency and Cost Multiplier
Unlike single-turn chatbots that make one LLM call per user message, an autonomous research agent typically executes **3 to 6 LLM calls per turn** (e.g., 1 Planner call + 2 Researcher tool-selection calls + 1 Responder synthesis call). Without careful architectural design, end-to-end latency can exceed 25–40 seconds and token consumption grows quadratically as raw tool outputs accumulate in message history.

## 2. Optimization Strategies for LangGraph Agents
1. **High-Throughput Flash-Tier Models for Agentic Loops:** Modern frontier-efficiency models (such as Google Gemini 3.8 Flash and Gemini 3.5 Flash-Lite) deliver sub-second time-to-first-token alongside strong structured output and native tool-calling accuracy, cutting multi-step research latency by 60%–75% compared to heavy reasoning models.
2. **Output Truncation & Snippet Budgeting at the Tool Boundary:** Tools should never dump 50,000 raw HTML tokens into graph state. Truncating and structuring tool outputs (e.g., top-k results with 400–600 character high-signal excerpts and metadata URLs) keeps the context window lean and improves synthesis accuracy.
3. **Planner Fast-Path Routing:** When a user asks a conversational follow-up—such as *"Summarize your previous report for a non-technical CEO"* or *"Which of those sources was published most recently?"*—a conditional edge after the `planner` node should route directly to `responder`, saving unnecessary web/API calls entirely.
4. **Bounded Iteration Guardrails:** Enforcing `max_iterations` inside the conditional edge between `researcher` and `execute_tools` guarantees deterministic termination even if external tools return ambiguous or empty results.
