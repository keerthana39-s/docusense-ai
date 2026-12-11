import os
import json
import math
from dotenv import load_dotenv
from groq import Groq
from langchain_groq import ChatGroq
from langchain_core.documents import Document

load_dotenv()


def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file!")

    # Dynamically pick the best active Groq chat model on your account
    client = Groq(api_key=api_key)
    available = [m.id for m in client.models.list().data]

    preferred = [
        "llama-3.3-70b-specdec",
        "meta-llama/llama-4-maverick-17b-128e-instruct",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "openai/gpt-oss-120b",
        "qwen/qwen3-32b",
        "llama-3.1-8b-instant",
        "openai/gpt-oss-20b",
    ]
    chosen_model = next((m for m in preferred if m in available), None)
    if not chosen_model:
        chat_models = [m for m in available if "whisper" not in m and "guard" not in m and "tts" not in m]
        chosen_model = chat_models[0]

    return ChatGroq(model=chosen_model, temperature=0, api_key=api_key)


def build_version_timeline(doc_registry: list[dict]) -> dict[str, list[dict]]:
    """Groups documents by doc_family and sorts them chronologically by effective_date & version."""
    families = {}
    for doc in doc_registry:
        fam = doc["doc_family"]
        families.setdefault(fam, []).append(doc)

    for fam in families:
        families[fam].sort(key=lambda d: (d["effective_date"], d["version"]))
    return families


def analyze_conflicts_and_authority(query: str, ranked_docs: list[tuple[Document, float]]) -> dict:
    """
    Inspects top retrieved chunks for:
    1. Highest-authority source
    2. Contradictory claims across different documents/versions
    3. Measurable, non-hallucinated confidence score
    """
    if not ranked_docs:
        return {
            "authoritative_doc": None,
            "conflicts": [],
            "version_evolution": [],
            "confidence_score": 0,
            "confidence_breakdown": {},
        }

    sorted_by_authority = sorted(
        ranked_docs,
        key=lambda item: (
            item[0].metadata.get("authority_score", 60),
            item[0].metadata.get("effective_date", "1970-01-01"),
            item[1],
        ),
        reverse=True,
    )
    top_auth_doc, top_rerank = sorted_by_authority[0]

    evidence_blocks = []
    for idx, (doc, score) in enumerate(ranked_docs, 1):
        meta = doc.metadata
        evidence_blocks.append(
            f"[Source {idx}] File: {meta['source']} | Version: {meta['version']} | "
            f"Date: {meta['effective_date']} | Status: {meta['status']} | "
            f"AuthorityScore: {meta['authority_score']} | Page: {meta['page']}\n"
            f"Text: {doc.page_content}"
        )

    llm = get_llm()
    audit_prompt = f"""You are an Enterprise Document Auditor. Analyze the retrieved document excerpts for the user's question.

User Question: {query}

Retrieved Excerpts:
{chr(10).join(evidence_blocks)}

Return ONLY a valid JSON object (no markdown, no extra text) with this exact schema:
{{
  "conflicts": [
    {{
      "doc_a": "filename 1",
      "claim_a": "what doc 1 says",
      "doc_b": "filename 2",
      "claim_b": "what doc 2 says",
      "severity": "HIGH or MEDIUM",
      "resolution": "which one governs based on APPROVED status and effective date"
    }}
  ],
  "version_evolution": [
    "short bullet showing how the policy changed across versions, if multiple versions exist"
  ]
}}

Rules:
- Only report a conflict if two documents state different numbers, rules, or conditions for the same topic.
- If there are no conflicts, return "conflicts": [].
- If there is only one version, return "version_evolution": [].
"""

    conflicts = []
    version_evolution = []
    try:
        response = llm.invoke(audit_prompt).content.strip()
        if response.startswith("```"):
            response = response.split("```")[1]
            if response.startswith("json"):
                response = response[4:]
        parsed = json.loads(response.strip())
        conflicts = parsed.get("conflicts", [])
        version_evolution = parsed.get("version_evolution", [])
    except Exception:
        conflicts = []
        version_evolution = []

    # Deterministic Confidence Formula
    norm_rerank = 1 / (1 + math.exp(-top_rerank))
    relevance_pts = round(norm_rerank * 40, 1)

    auth_score = top_auth_doc.metadata.get("authority_score", 60)
    authority_pts = round((auth_score / 100) * 40, 1)

    conflict_penalty = min(len(conflicts) * 5, 15)
    consistency_pts = round(20 - conflict_penalty, 1)

    total_confidence = round(min(relevance_pts + authority_pts + consistency_pts, 100), 1)

    return {
        "authoritative_doc": top_auth_doc.metadata,
        "conflicts": conflicts,
        "version_evolution": version_evolution,
        "confidence_score": total_confidence,
        "confidence_breakdown": {
            "Retrieval Relevance (max 40)": relevance_pts,
            "Document Authority (max 40)": authority_pts,
            "Cross-Doc Consistency (max 20)": consistency_pts,
        },
    }