from pydantic import BaseModel

# ======================================================
#   MODELADO
# ======================================================

class UploadRequest(BaseModel):
    title: str
    content: str

class GenerateEmbeddingsRequest(BaseModel):
    document_id: str

class SearchRequest(BaseModel):
    query: str

class AskRequest(BaseModel):
    question: str