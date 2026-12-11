# 🛡️ DocuSense AI — Authority-Aware Enterprise Document Intelligence Platform

> **Beyond Document Search:** Multi-document RAG with Automated Version Resolution, Contradiction Detection, and Evidence-Grounded Confidence Scoring.

## 🎯 Problem Statement
Traditional Retrieval-Augmented Generation (RAG) pipelines treat every uploaded document equally. In real enterprise environments containing multiple versions (`v1.0`, `v2.0`, `v3.0`) and unapproved drafts (`DRAFT`), naive RAG frequently cites outdated rules or unapproved drafts simply because they share keywords or newer file timestamps.

**DocuSense AI** solves this by introducing an **Authority & Governance Intelligence Layer** before answer generation.

## ✨ Key Features
- **Authority Metadata Extraction:** Automatically parses document version, effective date, and governance status (`APPROVED` = 100, `DRAFT` = 40, `SUPERSEDED` = 10) during PDF ingestion.
- **Hybrid Retrieval + Cross-Encoder Reranking:** Combines semantic search (`FAISS` + `all-MiniLM-L6-v2`) with sparse keyword matching (`BM25`), reranked via `ms-marco-MiniLM-L-6-v2`.
- **Automated Contradiction Detection:** Audits retrieved chunks across policy versions to flag conflicts and resolve which policy governs.
- **Deterministic Confidence Scoring & Hallucination Control:** Calculates confidence from retrieval relevance (40 pts), document authority (40 pts), and cross-document consistency (20 pts), refusing to answer when evidence falls below threshold.
- **Interactive Analytics & Live Evaluation Suite:** Includes a real-time conversational assistant, side-by-side version diff comparator, authority timeline charts, and an automated adversarial RAG benchmark.

## 🛠️ Tech Stack
- **Frontend:** Streamlit (Custom Dark Glassmorphism UI, Plotly)
- **Retrieval & Reranking:** LangChain, FAISS, Rank-BM25, Sentence-Transformers Cross-Encoder
- **LLM & Conflict Auditor:** Groq API (Dynamic Model Routing)
- **Document Parsing:** PyMuPDF (`pymupdf`)

## ⚙️ Local Setup & Installation
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/keerthana39-s/docusense-ai.git](https://github.com/keerthana39-s/docusense-ai.git)
   cd docusense-ai