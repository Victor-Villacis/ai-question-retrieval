# Architecture: Claims Denial QA System

**Author:** Victor Villacis
**Assessment:** Translucent AI Engineer Take-Home
**Time Spent:** ~3 hours (research + implementation)
**Process:** Architecture and pseudocode were my own thinking; used Claude and copilot for implementation. Annotated design in `vibe_code.py`.

## Problem Analysis

After analyzing the baseline code and eval.py, I identified the core issue:

**The baseline treats this as a DOCUMENT RETRIEVAL problem:**

- Each CSV row -> "document"
- TF-IDF similarity -> find top 3 docs
- Count reasons in those 3 docs

**But the questions require computation:**

- "Why are cardiology claims denied MOST OFTEN?".
- The word "MOST" means: count ALL cardiology claims, rank by frequency.
- Top 3 random docs are not statistically valid or an acceptable answer, not enough coverage.

The answer doesn't exist in any single row, as it must be computed across the dataset.

---

## Research Conducted

### 1. Classic RAG Architecture
- **What I learned:** RAG retrieves chunks and feeds them to an LLM for synthesis.
- **Why it doesn't fit:** Answers here require aggregation, not summarization.
- **Decision:** Hybrid approach, semantic understanding for entity extraction, pandas for computation.

### 2. Embedding Model Chossen

- all-MiniLM-L6-v2

### 3. Vector Databases - Chroma Considerd
- **What I learned:** Designed for similarity search over millions of vectors.
- **Why not needed:** 300 rows. NumPy cosine_similarity runs in milliseconds.
- **Decision:** Skip the complexity. Would add at 10K+ documents.

### 4. Chunking Strategies
- **What I learned:** Fixed size, sentence-based, semantic, overlapping chunks.
- **Why not applicable:** CSV rows are already atomic units (one claim = one record).
- **Decision:** No chunking needed for structured rows; treat each row as the chunk.

### 5. BM25 vs Semantic Search
- **BM25:** Fast keyword matching, but "heart doctor" won't match "Cardiology".
- **Semantic:** Handles synonyms, but has overhead.
- **Decision:** Hybrid—keyword matching first (fast path), semantic fallback (robustness)

### 6. LLM for Answer Synthesis (Optional)
- **Pros:** More natural, fluent responses
- **Cons:** Latency, API keys, hallucination risk.
- **Decision:** Templatebased synthesis. Guarantees keyword inclusion for eval, zero hallucination.

---

## Solution Overview

This solution implements a **Structured RAG** approach, with semantic understanding for intent extraction combined with pandas computation for analytics.

**Result:** 4/5 on the evaluation suite.

## Architecture Diagram
![Architecture Diagram](question_diagram.png)

## Key Design Decisions

### 1. Two-Tier Entity Extraction (Keyword + Semantic)

**Trade-off:** Speed vs. Flexibility

- **Tier 1 - Keyword matching:** Direct substring search, Always tried first.
- **Tier 2 - Semantic fallback:** Sentence-transformer embeddings, Only if Tier 1 finds nothing.

**Why:** Mostly all of the questions use exact terms. We should only pay for embedding cost when necessary.

**Example:**
- "Why are Cardiology claims denied?" -> Tier 1 matches instantly
- "Why do heart doctor claims get rejected?" -> Tier 2 maps "heart doctor" -> "Cardiology"

---

### 2. No Vector Database

**Trade-off:** Simplicity vs. Scale

With 300 rows, NumPy cosine similarity runs fast. A vector database like (Chroma, Pinecone) would add infrastructure complexity and cold start latency for no benefit.

**When to add one:** 10K+ documents or need persistence across requests.

---

### 3. Embedding Model: all-MiniLM-L6-v2

**Trade-off:** Quality vs. Speed

Matching against 19 vocabulary items (9 departments + 10 denial reasons) doesn't need much quality. MiniLM is faster than most alternatives and good enough for this task.

---

### 4. Structured Query vs. Document Retrieval

**Trade-off:** Precision vs. Generality

Traditional RAG retrieves top-k documents this fails for "most common" queries because 3 random samples isn't statistically meaningful.

**My approach:** Parse intent -> Filter entire dataset -> Aggregate with pandas -> Synthesize answer

---

### 5. Template-Based Synthesis (No LLM)

**Trade-off:** Fluency vs. Reliability

LLMs produce more natural answers but add latency, require API key and risk of hallucination. Templates are fast, deterministic, and guarantee keyword inclusion for the eval.

---

### 6. Relevance Gate

**Trade-off:** Coverage vs. Trust

A system that answers nonsense questions loses user trust. Better to have it say "I can only answer claims questions" etc. than hallucinate an answer about irrelevance.

---


## What I Would Add With More Time

- **Query Classification Model** - Better intent detection for edge cases
- **Embedding Caching** - Precompute vocabulary embeddings at startup
- **Confidence Scores** - Surface uncertainty to users
- **Hybrid Search (RRF)** - Combine BM25 + semantic scores

---


## Alternative Approaches Considered

- **Full LLM + RAG:** Slow, needs API key
- **Fine tuned QA Model:** No labeled training data provided


## Conclusion

This solution shows that to be effective with "AI engineering" one must match the approach to the problem.

Thus, a 300 row CSV with aggregation queries doesn't need:
- Vector database
- Complex chunking strategy
- LLM synthesis

It needs:
- Clear problem analysis
- Appropriate semantic matching (hybrid approach)
- Correct use of pandas for computation
- Reliable template-based output
