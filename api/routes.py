from fastapi import APIRouter, HTTPException
from uuid import uuid4

from app.api.schemas import (
    UploadRequest, 
    GenerateEmbeddingsRequest, 
    SearchRequest, 
    AskRequest
)
from app.repositories.document_repo import (
    add_document, 
    get_document, 
    get_all_documents,
    count_documents
)
from app.repositories.vector_repo import collection
from app.services.chunking import chunk_text
from app.services.embeddings import embed_text, embed_query
from app.services.rag import answer_question
from app.utils.similarity import distance_to_similarity
from app.core.logger import log

router = APIRouter()
# ======================================================
#   ENDPOINT: /
# ======================================================

@router.get("/")
def root():
    """Endpoint de bienvenida."""
    return {
        "message": "RAG API - Challenge Semana 4",
        "version": "1.0.0",
        "documentos_cargados": count_documents(),
        "ia_responsable": "Implementado"
    }
    
# ======================================================
#   ENDPOINT: /upload
# ======================================================

@router.post("/upload")
def upload_document(req: UploadRequest):
    if not req.title.strip() or not req.content.strip():
        raise HTTPException(400, "El título y/o contenido no pueden estar vacíos.")

    document_id = str(uuid4())
    
    # Normalizar caracteres
    clean_title = req.title.encode("latin1", "ignore").decode("utf-8", "ignore") if "�" in req.title else req.title
    clean_content = req.content.encode("latin1", "ignore").decode("utf-8", "ignore") if "�" in req.content else req.content

    add_document(document_id, clean_title, clean_content)
    log(f"Documento cargado: {document_id} - {clean_title[:50]}")

    return {
        "message": "Documento cargado correctamente",
        "document_id": document_id
    }

# ======================================================
#   ENDPOINT: /generate-embeddings
# ======================================================

@router.post("/generate-embeddings")
def generate_embeddings(req: GenerateEmbeddingsRequest):
    doc = get_document(req.document_id)
    if not doc:
        raise HTTPException(404, "Documento no encontrado")

    # Chunking
    chunks = chunk_text(doc["content"])
    chunk_texts = [c.page_content for c in chunks]

    # Embeddings
    embeddings = embed_text(chunk_texts)

    # Guardar en ChromaDB
    chunk_ids = [f"{req.document_id}_chunk_{i}" for i in range(len(chunks))]
    collection.add(
        ids=chunk_ids,
        embeddings=embeddings,
        documents=chunk_texts,
        metadatas=[{"document_id": req.document_id, "title": doc["title"]} for _ in chunk_ids]
    )

    log(f"Embeddings: doc={req.document_id}, chunks={len(chunk_ids)}")

    return {
        "message": "Embeddings generados correctamente",
        "document_id": req.document_id
    }

# ======================================================
#   ENDPOINT: /generate-embeddings/all
# ======================================================
@router.post("/generate-embeddings/all")
def generate_embeddings_all():
    docs = dict(get_all_documents())
    if not docs:
        raise HTTPException(400, "No hay documentos cargados")

    total_chunks = 0
    for document_id, doc in docs.items():
        chunks = chunk_text(doc["content"])
        chunk_texts = [c.page_content for c in chunks]
        embeddings = embed_text(chunk_texts)
        
        chunk_ids = [f"{document_id}_chunk_{i}" for i in range(len(chunks))]
        collection.add(
            ids=chunk_ids,
            embeddings=embeddings,
            documents=chunk_texts,
            metadatas=[{"document_id": document_id, "title": doc["title"]} for _ in chunk_ids]
        )
        
        total_chunks += len(chunks)
        log(f"Embeddings: doc={document_id}, chunks={len(chunks)}")

    return {
        "message": "Embeddings generados para todos los documentos",
        "documentos_procesados": len(docs),
        "chunks_totales": total_chunks
    }

# ======================================================
#   ENDPOINT: /search
# ======================================================
@router.post("/search")
def search_documents(req: SearchRequest):
    query_embedding = embed_query(req.query)
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )

    response = []
    if results["ids"] and len(results["ids"][0]) > 0:
        for i in range(len(results["ids"][0])):
            doc_id = results["metadatas"][0][i]["document_id"]
            doc = get_document(doc_id)
            
            if not doc:  # Skip si doc no existe
                continue
                
            distance = results["distances"][0][i]
            similarity = distance_to_similarity(distance)

            response.append({
                "document_id": doc_id,
                "title": doc["title"],
                "content_snippet": results["documents"][0][i][:180] + "...",
                "similarity_score": similarity
            })

    log(f"Search: '{req.query[:50]}' → {len(response)} resultados")
    return {"results": response}

# ======================================================
#   ENDPOINT: /ask
# ======================================================
@router.post("/ask")
def ask_question(req: AskRequest):
    """Genera respuesta usando RAG."""
    result = answer_question(req.question)
    return result

    # 2. RETRIEVE: Buscar contexto relevante
    query_embedding = embed_query(req.question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )
    # si no hay documentos relevantes
    if not results["documents"][0]:
        return {
            "question": req.question,
            "answer": "No cuento con información suficiente para responder a esta consulta.",
            "grounded": False,
            "context_used": "",
            "similarity_score": 0
        }

    distance = results["distances"][0][0]
    similarity = distance_to_similarity(distance)

    if similarity < 0.5:
        log(f"Ask ejecutado: question='{req.question}', similitud baja={similarity}")
        return {
            "question": req.question,
            "answer": "No cuento con información suficiente para responder a esta consulta.",
            "grounded": False,
            "context_used": results["documents"][0][0][:200] + "...",
            "similarity_score": similarity
        }

    # Construir el contexto a partir de los chunks recuperados
    context = "\n\n".join(results["documents"][0])

    # 3. GENERATE: Generar respuesta usando el contexto
    prompt = f"""Responde SOLO usando el siguiente contexto. 
Si la información no está aquí, di: "No cuento con información suficiente para responder a esta consulta."

Pregunta: {req.question}

Contexto:
{context}


Respuesta:
"""
    # Generar la respuesta
    try:
        llm_response = co.chat(
            model="command-r-plus-08-2024",
            messages=[{"role": "user", "content": prompt}]
        )
        answer = llm_response.message.content[0].text
    except Exception:
        raise HTTPException(500, "El servicio externo no pudo generar la respuesta.")

    grounded = "No cuento con información suficiente" not in answer

    log(f"Ask ejecutado: question='{req.question}', grounded={grounded}")

    return {
        "question": req.question,
        "answer": answer,
        "grounded": grounded,
        "context_used": context[:400] + "...",
        "similarity_score": similarity
    }

# ======================================================
#   ENDPOINT: /health para chequeo de estado
# ======================================================
@router.get("/health")
def health_check():
    """Verifica el estado del sistema."""
    from app.core.config import COHERE_API_KEY
    return {
        "status": "healthy",
        "documents": count_documents(),
        "cohere_connected": COHERE_API_KEY is not None
    }