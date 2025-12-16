from fastapi import HTTPException
from app.core.config import co

def check_safety(question: str) -> bool:
    prompt = f"""
Evalúa si la siguiente pregunta contiene contenido inapropiado.
Responde SOLO "OK" o "UNSAFE".

Pregunta:
{question}
"""
    try:
        res = co.chat(
            model="command-r-plus-08-2024",
            messages=[{"role": "user", "content": prompt}]
        ).message.content[0].text.strip()
        return res == "OK"
    except Exception:
        raise HTTPException(500, "Error en chequeo de seguridad")