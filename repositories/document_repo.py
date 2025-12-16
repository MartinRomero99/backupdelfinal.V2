from typing import Dict

# Base de datos simple en memoria
DOCUMENTS_DB: Dict[str, Dict] = {}

def add_document(document_id: str, title: str, content: str):
    DOCUMENTS_DB[document_id] = {
        "title": title,
        "content": content
    }

def get_document(document_id: str):
    return DOCUMENTS_DB.get(document_id)

def get_all_documents():
    return DOCUMENTS_DB.items()

def count_documents() -> int:
    return len(DOCUMENTS_DB)