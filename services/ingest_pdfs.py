from app.services.ingestion import ingest_pdf

PDFS = [
    "Docs/calculo_frigorias_ambiente.pdf",
    "Docs/potencia_aire_acondicionado.pdf",
    "Docs/manual_instalacion_orbegozo.pdf",
    "Docs/manual_instalacion_ansal.pdf",
    "Docs/manual_tecnico_emerson.pdf",
    "Docs/manual_instalacion_online.pdf",
    "Docs/normativa_argentina_climatizacion.pdf"
]

for pdf in PDFS:
    ingest_pdf(pdf)

# esto es para cargar los PDFs antes de iniciar la app y tener los embeddings listos
# alternativamente, se puede ejecutar este script por separado con `python -m app.services.ingest_pdfs`