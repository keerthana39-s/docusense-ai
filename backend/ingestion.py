import os
import re
import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


AUTHORITY_SCORES = {
    "APPROVED": 100,
    "ACTIVE": 100,
    "FINAL": 100,
    "UNKNOWN": 60,
    "DRAFT": 40,
    "SUPERSEDED": 10,
    "ARCHIVED": 10,
    "EXPIRED": 10,
}


def extract_authority_metadata(text: str, filename: str) -> dict:
    """Extracts Version, Effective Date, Approval Status, and Authority Score."""
    ver_match = re.search(r"(?:Version|Ver|v)[:\s]*([0-9]+(?:\.[0-9]+)?(?:-[A-Za-z]+)?)", text, re.IGNORECASE)
    if not ver_match:
        ver_match = re.search(r"(20[0-9]{2})", filename)
    version = ver_match.group(1) if ver_match else "1.0"

    date_match = re.search(r"(?:Effective\s*Date|Date)[:\s]*([0-9]{4}-[0-9]{2}-[0-9]{2})", text, re.IGNORECASE)
    effective_date = date_match.group(1) if date_match else "1970-01-01"

    status_match = re.search(
        r"(?:Status)[:\s]*(APPROVED|ACTIVE|FINAL|DRAFT|SUPERSEDED|ARCHIVED|EXPIRED)",
        text,
        re.IGNORECASE,
    )
    if status_match:
        status = status_match.group(1).upper()
    elif "draft" in filename.lower() or "draft" in text.lower():
        status = "DRAFT"
    elif "superseded" in text.lower():
        status = "SUPERSEDED"
    else:
        status = "UNKNOWN"

    family = re.sub(r"(_?20[0-9]{2}|_?v[0-9]+|_?draft|_?final|\.pdf)", "", filename, flags=re.IGNORECASE)
    family = family.replace("_", " ").strip().title()

    authority_score = AUTHORITY_SCORES.get(status, 60)

    return {
        "source": filename,
        "doc_family": family,
        "version": version,
        "effective_date": effective_date,
        "status": status,
        "authority_score": authority_score,
    }


def load_and_chunk_pdfs(data_dir: str = "data") -> tuple[list[Document], list[dict]]:
    """Reads all PDFs in data_dir, extracts page-level text + metadata, and splits into chunks."""
    all_chunks = []
    doc_registry = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    if not os.path.exists(data_dir):
        return [], []

    for filename in sorted(os.listdir(data_dir)):
        if not filename.lower().endswith(".pdf"):
            continue

        filepath = os.path.join(data_dir, filename)
        pdf = pymupdf.open(filepath)

        full_text = ""
        page_texts = []
        for page_idx, page in enumerate(pdf):
            text = page.get_text("text").strip()
            full_text += text + "\n"
            page_texts.append((page_idx + 1, text))

        base_meta = extract_authority_metadata(full_text, filename)
        base_meta["total_pages"] = len(pdf)
        doc_registry.append(base_meta)

        for page_num, text in page_texts:
            if not text:
                continue
            chunks = splitter.create_documents(
                texts=[text],
                metadatas=[{**base_meta, "page": page_num}],
            )
            all_chunks.extend(chunks)

        pdf.close()

    return all_chunks, doc_registry