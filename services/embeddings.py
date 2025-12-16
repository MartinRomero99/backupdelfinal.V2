from fastapi import HTTPException
from typing import List
from app.core.config import co
from app.core.logger import log


def embed_text(text: str) -> List[float]:
    """
    Genera embedding para un texto (document chunk).
    """
    try:
        response = co.embed(
            model="embed-multilingual-v3.0",
            texts=[text],                  # SIEMPRE lista
            input_type="search_document",
            embedding_types=["float"]
        )

        # Cohere v2 → acceso correcto
        return response.embeddings.float_[0]

    except Exception as e:
        log(f"ERROR generando embedding documento: {str(e)[:120]}")
        raise HTTPException(
            status_code=500,
            detail="El servicio externo no pudo procesar el documento."
        )


def embed_query(query: str) -> List[float]:
    """
    Genera embedding optimizado para consultas.
    """
    try:
        response = co.embed(
            model="embed-multilingual-v3.0",
            texts=[query],
            input_type="search_query",
            embedding_types=["float"]
        )

        return response.embeddings.float_[0]

    except Exception as e:
        log(f"ERROR generando embedding query: {str(e)[:120]}")
        raise HTTPException(
            status_code=500,
            detail="El servicio externo no pudo procesar la consulta."
        )
