"""
Orquestador impulsado por LLM.
Clasifica la intención del usuario y decide qué servicio usar.
"""

from app.core.config import co
from app.core.logger import log
from fastapi import HTTPException

def classify_intent(question: str) -> str:
    """
    Clasifica la intención de la pregunta usando LLM.
    
    Retorna:
        - "saludo": Saludos, despedidas, presentaciones
        - "tecnica": Preguntas técnicas sobre HVAC/aires acondicionados
        - "fuera_dominio": Cualquier otro tema
    """
    
    classification_prompt = f"""Eres un clasificador de intenciones para un asistente técnico de aires acondicionados.

Clasifica la siguiente pregunta en UNA de estas categorías:
- "saludo": Si es un saludo, despedida, agradecimiento o pregunta sobre quién eres
- "tecnica": Si es una pregunta técnica sobre aires acondicionados, refrigeración, instalación, mantenimiento, diagnóstico, normas, seguridad
- "fuera_dominio": Cualquier otro tema que NO sea aires acondicionados

Si la pregunta NO puede ser respondida por un técnico instalador de aires acondicionados en su trabajo diario, clasifícala como fuera_dominio
Responde SOLO con una palabra: saludo, tecnica o fuera_dominio

Pregunta del usuario:
{question}

Clasificación:"""
    try:
        response = co.chat(
            model="command-r-plus-08-2024",
            messages=[{"role": "user", "content": classification_prompt}]
        )
        
        intent = response.message.content[0].text.strip().lower()
        
        # Normalizar respuesta
        if "saludo" in intent:
            intent = "saludo"
        elif "tecnica" in intent or "técnica" in intent:
            intent = "tecnica"
        elif "fuera" in intent or "dominio" in intent:
            intent = "fuera_dominio"
        else:
            # Default: si no entendió, asumimos técnica
            intent = "tecnica"
        
        log(f"ORCHESTRATOR → Pregunta: '{question[:50]}' | Intent: {intent}")
        
        return intent
        
    except Exception as e:
        log(f"ERROR en clasificación de intent: {str(e)[:100]}")
        # Si falla el LLM, defaultear a técnica (para no romper el flujo)
        return "tecnica"