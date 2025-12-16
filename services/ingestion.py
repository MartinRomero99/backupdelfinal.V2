"""
Servicio de ingestión de documentos PDF para el sistema RAG.

Responsabilidades:
- Leer PDFs
- Extraer texto
- Dividir en chunks
- Generar embeddings
- Guardar en ChromaDB con metadata
"""
import os
from uuid import uuid4
from typing import List
from pypdf import PdfReader
import time

from app.services.chunking import chunk_text
from app.services.embeddings import embed_text
from app.repositories.vector_repo import collection
from app.core.logger import log


def load_pdf_text(pdf_path: str) -> str:
    """
    Extrae todo el texto de un archivo PDF.
    """
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def ingest_pdf(
    pdf_path: str,
    source_name: str | None = None
) -> dict:
    """
    Ingiere un PDF en la base vectorial.

    Args:
        pdf_path: Ruta al archivo PDF
        source_name: Nombre lógico del documento (para metadata). Si es None, se usa el nombre del archivo.

    Returns:
        dict con información del proceso
    """

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"No se encontró el archivo: {pdf_path}")
    log(f"INGESTION → Iniciando ingestión del PDF: {pdf_path}")

    # 1. Extraer texto
    full_text = load_pdf_text(pdf_path)

    if not full_text.strip():
        raise ValueError("El PDF no contiene texto extraíble.")

    # 2. Chunking
    chunks: List[str] = chunk_text(full_text)
    log(f"INGESTION → Texto dividido en {len(chunks)} chunks")

    # 3. Preparar datos para Chroma
    documents = []
    embeddings = []
    metadatas = []
    ids = []

    source = source_name or os.path.basename(pdf_path)

    for i, chunk in enumerate(chunks):
        documents.append(chunk.page_content)
        embeddings.append(embed_text(chunk.page_content))
        metadatas.append({
            "source": source,
            "chunk_index": i,
            "type": "pdf"
        })
        ids.append(str(uuid4()))
        
        time.sleep(1.6)  # Evitar sobrecarga en el servicio de embeddings

    # 4. Guardar en ChromaDB
    collection.add(
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

    log(f"INGESTION → PDF '{source}' indexado correctamente")

    return {
        "status": "success",
        "source": source,
        "chunks_added": len(chunks)
    }
