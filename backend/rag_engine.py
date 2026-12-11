from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from backend.intelligence import get_llm, analyze_conflicts_and_authority


class DocuSenseEngine:
    def __init__(self, chunks: list[Document]):
        self.chunks = chunks
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)

        tokenized_corpus = [doc.page_content.lower().split() for doc in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.llm = get_llm()

    def hybrid_search_and_rerank(self, query: str, top_k: int = 5) -> list[tuple[Document, float]]:
        """Combines FAISS semantic search + BM25 keyword search, then reranks with Cross-Encoder."""
        semantic_docs = self.vector_store.similarity_search(query, k=8)

        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_bm25_idx = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:8]
        keyword_docs = [self.chunks[i] for i in top_bm25_idx]

        seen = set()
        candidates = []
        for doc in semantic_docs + keyword_docs:
            key = (doc.metadata["source"], doc.metadata["page"], doc.page_content[:80])
            if key not in seen:
                seen.add(key)
                candidates.append(doc)

        pairs = [[query, doc.page_content] for doc in candidates]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def ask(self, query: str) -> dict:
        """Full Authority-Aware RAG pipeline with conflict detection & measurable confidence."""
        ranked_docs = self.hybrid_search_and_rerank(query, top_k=5)

        if not ranked_docs or ranked_docs[0][1] < -4.0:
            return {
                "answer": "INFORMATION NOT FOUND: The uploaded documents do not contain sufficient evidence to answer this question.",
                "sources": [],
                "intelligence": {
                    "authoritative_doc": None,
                    "conflicts": [],
                    "version_evolution": [],
                    "confidence_score": 0,
                    "confidence_breakdown": {},
                },
            }

        intel = analyze_conflicts_and_authority(query, ranked_docs)

        auth_sorted = sorted(
            ranked_docs,
            key=lambda x: (x[0].metadata["authority_score"], x[0].metadata["effective_date"]),
            reverse=True,
        )

        context_str = ""
        sources_list = []
        for doc, score in auth_sorted:
            m = doc.metadata
            context_str += (
                f"\n---\nDocument: {m['source']} | Version: {m['version']} | "
                f"Date: {m['effective_date']} | Status: {m['status']} | "
                f"AuthorityScore: {m['authority_score']} | Page: {m['page']}\n"
                f"Content: {doc.page_content}\n"
            )
            sources_list.append({
                "source": m["source"],
                "version": m["version"],
                "effective_date": m["effective_date"],
                "status": m["status"],
                "authority_score": m["authority_score"],
                "page": m["page"],
                "rerank_score": round(float(score), 2),
                "excerpt": doc.page_content,
            })

        prompt = f"""You are DocuSense AI, an Authority-Aware Enterprise Document Intelligence Assistant.
Answer the user's question strictly using ONLY the provided context.

CRITICAL AUTHORITY RULES:
1. Always treat documents with Status = APPROVED (AuthorityScore 100) and the latest Effective Date as the governing current policy.
2. NEVER treat a DRAFT or SUPERSEDED document as the current official rule.
3. If a DRAFT or SUPERSEDED document mentions a different number or rule, explicitly note that it is outdated or unapproved.
4. Always cite the exact Document Name and Page Number in your answer.
5. If the answer is not in the context, state: "INFORMATION NOT FOUND in the uploaded documents."

Context:
{context_str}

User Question: {query}

Provide a clear, concise, executive-ready answer:"""

        # Refresh LLM handle dynamically so model stays active
        self.llm = get_llm()
        answer = self.llm.invoke(prompt).content.strip()

        return {
            "answer": answer,
            "sources": sources_list,
            "intelligence": intel,
        }

