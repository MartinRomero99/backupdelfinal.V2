from app.services.safety import check_safety
from app.services.embeddings import embed_query
from app.utils.similarity import distance_to_similarity
from app.repositories.vector_repo import collection
from app.core.config import co
from app.core.logger import log
from fastapi import HTTPException

def answer_question(question: str):
    """
    Responde una pregunta usando RAG.
    Retorna diccionario con answer, grounded, context_used, similarity_score.
    """
    
    # 1. Safety check
    if not check_safety(question):
        return {
            "question": question,
            "answer": "La pregunta contiene contenido inapropiado y no puedo responderla.",
            "grounded": False,
            "context_used": "",
            "similarity_score": 0
        }

    # 2. Retrieve
    query_embedding = embed_query(question)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    # 3. Check if results exist
    if not results["documents"][0]:
        return {
            "question": question,
            "answer": "No cuento con información suficiente para responder a esta consulta.",
            "grounded": False,
            "context_used": "",
            "similarity_score": 0
        }

    # 4. Calculate similarity
    distance = results["distances"][0][0]
    similarity = distance_to_similarity(distance)

    # 5. Check threshold
    if similarity < 0.5:
        log(f"Similitud baja: {similarity} para pregunta: {question[:50]}")
        return {
            "question": question,
            "answer": "No cuento con información suficiente para responder a esta consulta.",
            "grounded": False,
            "context_used": results["documents"][0][0][:200] + "...",
            "similarity_score": similarity
        }

    # 6. Build context
    context = "\n\n".join(results["documents"][0])

    # 7. Generate answer
    prompt = f""" Responde SOLO usando el siguiente contexto.
    Responde como un técnico instalador profesional de aires acondicionados, de forma clara, precisa y didáctica. 
    Si la información no está aquí, di: "No cuento con información suficiente para responder a esta consulta."

Pregunta: {question}

Contexto:
{context}

Respuesta:"""

    try:
        llm_response = co.chat(
            model="command-r-plus-08-2024",
            messages=[{"role": "user", "content": prompt}]
        )
        answer = llm_response.message.content[0].text.strip()
    except Exception as e:
        log(f"ERROR en LLM: {str(e)[:100]}")
        raise HTTPException(500, "El servicio externo no pudo generar la respuesta.")

    # 8. Check grounding
    grounded = "no cuento con información suficiente" not in answer.lower()

    log(f"Ask: '{question[:50]}' | Grounded: {grounded} | Similitud: {similarity}")

    return {
        "question": question,
        "answer": answer,
        "grounded": grounded,
        "context_used": context[:400] + "...",
        "similarity_score": similarity,
        "source": "rag"
    }