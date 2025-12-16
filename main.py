from fastapi import FastAPI
from app.api.routes import router
from app.repositories.document_repo import count_documents

app = FastAPI(title="RAG API")

app.include_router(router)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "documents": count_documents()
    }

# para iniciar la app:  uvicorn app.main:app --reload
# ubicarse en la carpeta challengeFinalPi en el cmd para correr el comando