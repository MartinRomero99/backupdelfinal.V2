def distance_to_similarity(distance: float) -> float:
    """
    Convierte distancia de ChromaDB a similitud (0-1).
    ChromaDB usa distancia euclidiana o coseno.
    Menor distancia = Mayor similitud
    """
    # Para distancia coseno: similarity = 1 - (distance / 2)
    # Normalizamos para que quede entre 0 y 1
    similarity = max(0.0, 1.0 - (distance / 2.0))
    return round(similarity, 4)