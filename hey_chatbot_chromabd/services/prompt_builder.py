"""
prompt_builder.py
Construye el prompt dinámico (RAG adaptativo) para el LLM.

Integra:
  - Perfil del usuario: cluster_id, features financieras
  - Contexto semántico recuperado desde Milvus
  - Historial reciente de la sesión actual

Basado en la estructura de datos del script Hey Banco:
  Clientes: ingreso_mensual_mx, score_buro, satisfaccion_1_10,
             es_hey_pro, tiene_seguro, usa_hey_shop, etc.
  Transacciones: categoria_mcc, canal, monto, cashback_generado, etc.
  Conversaciones: texto_completo (Usuario/Asistente turnos)
"""

import logging

logger = logging.getLogger(__name__)

# ── Descripción de clusters (personalidad financiera) ────────────────────────
# Estos perfiles se derivarían del análisis KMeans sobre los embeddings.
# Definidos como mock basado en las variables del dataset Hey Banco.
CLUSTER_PROFILES: dict[int, dict] = {
    0: {
        "nombre":     "Ahorrador Cauteloso",
        "descripcion": (
            "Cliente con bajo uso de crédito, alta antigüedad, prefiere canales digitales. "
            "Valora la seguridad y la transparencia. Raramente usa productos premium."
        ),
        "tono": "formal y tranquilizador",
    },
    1: {
        "nombre":     "Usuario Premium Activo",
        "descripcion": (
            "Cliente Hey Pro con alto ingreso mensual, score de buró elevado y seguro contratado. "
            "Usa Hey Shop, prefiere respuestas rápidas y soluciones directas. "
            "Alta frecuencia transaccional en categorías de restaurantes y viajes."
        ),
        "tono": "ejecutivo y conciso",
    },
    2: {
        "nombre":     "Nuevo Digital",
        "descripcion": (
            "Usuario joven con poca antigüedad, apertura vía app, transacciones pequeñas frecuentes. "
            "Muy activo en e-commerce. Puede tener dudas sobre productos básicos."
        ),
        "tono": "amigable y didáctico",
    },
    3: {
        "nombre":     "Receptor de Remesas",
        "descripcion": (
            "Cliente que recibe remesas internacionales de forma recurrente. "
            "Sensible al tipo de cambio. Prefiere operaciones en efectivo y transferencias."
        ),
        "tono": "cercano y en lenguaje simple",
    },
    4: {
        "nombre":     "Inversor Moderado",
        "descripcion": (
            "Cliente con saldo elevado, baja utilización de crédito, interesado en rendimientos. "
            "Solicita información sobre CETES, fondos y plazos fijos."
        ),
        "tono": "profesional y orientado a datos",
    },
    # Clusters genéricos para los restantes (5-9)
    **{
        k: {
            "nombre":      f"Perfil General {k}",
            "descripcion": "Cliente con comportamiento mixto. Se adapta según el contexto de la consulta.",
            "tono":        "neutro y servicial",
        }
        for k in range(5, 10)
    },
}

DEFAULT_CLUSTER = {
    "nombre":     "Cliente General",
    "descripcion": "No se identificó un perfil específico. Se responde de forma genérica.",
    "tono":       "neutro y servicial",
}


def _format_context_hits(hits: list[dict], max_chars_per_hit: int = 500) -> str:
    """Formatea los resultados de Milvus en texto legible para el prompt."""
    if not hits:
        return "No se encontró historial relevante para esta consulta."

    lines = []
    for i, h in enumerate(hits, 1):
        preview = h.get("texto_completo", "")[:max_chars_per_hit]
        score = h.get("score", 0)
        lines.append(
            f"[Conversación {i} | similitud={score:.2f} | turnos={h.get('num_turnos', '?')}]\n"
            f"{preview}{'...' if len(h.get('texto_completo','')) > max_chars_per_hit else ''}"
        )
    return "\n\n".join(lines)


def build_prompt(
    user_message: str,
    user_id: str,
    cluster_id: int | None,
    context_hits: list[dict],
    session_history: list[dict] | None = None,
    user_features: dict | None = None,
) -> str:
    """
    Construye el prompt completo para el LLM.

    Args:
        user_message:    Mensaje actual del usuario.
        user_id:         ID del usuario (ej. "USR-00042").
        cluster_id:      Cluster KMeans del usuario (0-9).
        context_hits:    Resultados de búsqueda semántica en Milvus.
        session_history: Historial de la sesión actual [(role, content), ...].
        user_features:   Features financieras del usuario (del dataset de clientes).

    Returns:
        String con el prompt completo listo para enviar al LLM.
    """
    # 1. Perfil de cluster
    profile = CLUSTER_PROFILES.get(cluster_id, DEFAULT_CLUSTER) if cluster_id is not None else DEFAULT_CLUSTER

    # 2. Features del usuario (mock si no se proveen)
    if not user_features:
        user_features = _mock_user_features(user_id)

    features_text = _format_user_features(user_features)

    # 3. Contexto recuperado de Milvus
    context_text = _format_context_hits(context_hits)

    # 4. Historial de sesión actual
    history_text = ""
    if session_history:
        turns = []
        for entry in session_history[-6:]:   # máximo últimas 6 interacciones
            role = "Usuario" if entry["role"] == "user" else "Asistente"
            turns.append(f"{role}: {entry['content']}")
        history_text = "\n".join(turns)

    # 5. Ensamblado final del prompt
    prompt = f"""Eres un asistente financiero virtual de Hey Banco, especializado y empático.
Tu tono debe ser: {profile['tono']}.

═══════════════════════════════════════════
PERFIL DEL USUARIO
═══════════════════════════════════════════
ID: {user_id}
Segmento: {profile['nombre']}
Comportamiento: {profile['descripcion']}

FEATURES FINANCIERAS RELEVANTES:
{features_text}

═══════════════════════════════════════════
HISTORIAL SEMÁNTICO RECUPERADO (RAG)
═══════════════════════════════════════════
Las siguientes son conversaciones previas similares recuperadas de la base de conocimiento:

{context_text}

═══════════════════════════════════════════
CONVERSACIÓN ACTUAL
═══════════════════════════════════════════
{history_text}
Usuario: {user_message}
Asistente:"""

    logger.debug(f"Prompt construido ({len(prompt)} chars) para user_id={user_id} cluster={cluster_id}")
    return prompt


# ── Mock de features del usuario ─────────────────────────────────────────────

def _mock_user_features(user_id: str) -> dict:
    """
    Genera features mock basadas en el dataset hey_clientes.
    En producción se consultaría la base de datos real.
    """
    # Simulamos variación basada en el hash del user_id
    seed = sum(ord(c) for c in user_id) % 100
    return {
        "ingreso_mensual_mx":   round(8000 + seed * 420, 2),
        "score_buro":           seed * 6 + 450,
        "satisfaccion_1_10":    round(5 + (seed % 5) + 0.5, 1),
        "es_hey_pro":           seed > 60,
        "nomina_domiciliada":   seed > 40,
        "recibe_remesas":       seed < 20,
        "usa_hey_shop":         seed > 50,
        "tiene_seguro":         seed > 70,
        "nivel_educativo":      ["Secundaria", "Preparatoria", "Universidad", "Postgrado"][seed % 4],
        "antiguedad_dias":      seed * 30 + 90,
        # Features de productos (de hey_productos_limpiado.csv)
        "num_productos":        (seed % 4) + 1,
        "saldo_total":          round(seed * 1500.0, 2),
        "utilizacion_promedio": round((seed % 80) / 100, 2),
        "ratio_deuda_promedio": round((seed % 60) / 100, 2),
        # Features de transacciones
        "tasa_aprobacion":      round(0.75 + (seed % 25) / 100, 2),
        "cashback_total":       round(seed * 12.5, 2),
        "es_internacional_pct": round((seed % 30) / 100, 2),
    }


def _format_user_features(features: dict) -> str:
    """Formatea las features en texto legible para el prompt."""
    labels = {
        "ingreso_mensual_mx":   "Ingreso mensual (MXN)",
        "score_buro":           "Score Buró",
        "satisfaccion_1_10":    "Satisfacción (1-10)",
        "es_hey_pro":           "Hey Pro",
        "nomina_domiciliada":   "Nómina domiciliada",
        "recibe_remesas":       "Recibe remesas",
        "usa_hey_shop":         "Usa Hey Shop",
        "tiene_seguro":         "Tiene seguro",
        "nivel_educativo":      "Nivel educativo",
        "antiguedad_dias":      "Antigüedad (días)",
        "num_productos":        "Número de productos",
        "saldo_total":          "Saldo total (MXN)",
        "utilizacion_promedio": "Utilización promedio crédito",
        "ratio_deuda_promedio": "Ratio de deuda promedio",
        "tasa_aprobacion":      "Tasa de aprobación transacciones",
        "cashback_total":       "Cashback acumulado (MXN)",
        "es_internacional_pct": "% transacciones internacionales",
    }

    lines = []
    for key, label in labels.items():
        val = features.get(key)
        if val is None:
            continue
        if isinstance(val, bool):
            val = "Sí" if val else "No"
        elif isinstance(val, float) and 0 < val < 1:
            val = f"{val * 100:.1f}%"
        lines.append(f"  • {label}: {val}")

    return "\n".join(lines)
