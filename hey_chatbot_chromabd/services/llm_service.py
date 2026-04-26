"""
llm_service.py
LLM con OpenAI como proveedor principal y mock como fallback.
"""

import logging
import os
import random

logger = logging.getLogger(__name__)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mock")

_MOCK_RESPONSES: dict[str, list[str]] = {
    "saludo":       ["¡Hola! Soy el asistente de Hey Banco. ¿En qué puedo ayudarte hoy?",
                     "¡Bienvenido/a! ¿Con qué puedo ayudarte?"],
    "saldo":        ["Tu saldo disponible es de $12,450.00 MXN. ¿Deseas ver tus movimientos?",
                     "Tienes $8,230.50 MXN disponibles. ¿Necesitas algo más?"],
    "transferencia":["Para transferir ve a 'Mover dinero' en la app. ¿A quién deseas enviar?",
                     "Las transferencias SPEI se procesan en minutos. ¿Tienes la CLABE del destinatario?"],
    "credito":      ["Tu límite es $30,000 MXN con 42% de utilización. ¿Quieres diferir alguna compra?",
                     "Puedo ayudarte con estado de cuenta, diferimientos o aumento de límite."],
    "diferir":      ["Para diferir: Tarjetas → selecciona el cargo → Diferir. Disponible en 3, 6, 9 y 12 meses.",
                     "Aplica en compras mayores a $500 MXN. El nuevo plan aparece en tu próximo corte."],
    "remesas":      ["Tipo de cambio interbancario, sin comisión de recepción. ¿Algo más?",
                     "Las remesas se acreditan en máximo 2 días hábiles."],
    "inversion":    ["Fondo Hey al 11.5% TIIE anual, CETES desde $100 MXN. ¿Cuánto quieres invertir?",
                     "El Fondo Hey es líquido — retiras cuando quieras sin penalización."],
    "seguro":       ["Seguros de vida, gastos médicos y auto disponibles. ¿Quieres cotizar?",
                     "Tu seguro Hey Protege está activo. ¿Necesitas revisar coberturas?"],
    "cashback":     ["Hasta 3% en restaurantes, gasolina, supermercados y suscripciones. Se abona a tu saldo."],
    "problema":     ["Lamento el inconveniente. ¿Me puedes dar la fecha y monto del cargo?",
                     "Registraré tu caso. ¿Tienes el número de rastreo o folio de la operación?"],
    "default":      ["¿Puedes darme más detalles? Puedo ayudarte con saldos, tarjetas, inversiones y más.",
                     "Con gusto te ayudo. ¿Se trata de tu tarjeta, una transferencia u otro producto?",
                     "Para orientarte mejor, ¿con qué servicio de Hey Banco necesitas ayuda?"],
}

_KEYWORDS: dict[str, list[str]] = {
    "saludo":       ["hola", "buenas", "buenos", "hey", "inicio", "saludos"],
    "saldo":        ["saldo", "cuánto tengo", "disponible", "balance", "dinero tengo"],
    "transferencia":["transferencia", "transferir", "enviar", "mandar", "spei", "clabe"],
    "credito":      ["tarjeta", "crédito", "límite", "estado de cuenta", "corte"],
    "diferir":      ["diferir", "meses", "mensualidad", "plazos", "diferido"],
    "remesas":      ["remesa", "dólar", "internacional", "envío", "estados unidos"],
    "inversion":    ["invers", "rendimiento", "cetes", "fondo", "ahorr", "plazo"],
    "seguro":       ["seguro", "protege", "cobertura", "siniestro", "póliza"],
    "cashback":     ["cashback", "reembolso", "puntos", "beneficio"],
    "problema":     ["problema", "error", "fallo", "no funciona", "urgente", "queja", "robo"],
}

def _classify(text: str) -> str:
    lower = text.lower()
    for cat, kws in _KEYWORDS.items():
        if any(kw in lower for kw in kws):
            return cat
    return "default"

def _mock_response(prompt: str) -> str:
    return random.choice(_MOCK_RESPONSES.get(_classify(prompt), _MOCK_RESPONSES["default"]))

def _openai_response(prompt: str) -> str:
    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        completion = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": (
                    "Eres un asistente financiero de Hey Banco, empático y conciso. "
                    "Responde SIEMPRE en español. Usa el contexto del prompt para personalizar tu respuesta. "
                    "Si no tienes información suficiente, pide más detalles amablemente."
                )},
                {"role": "user", "content": prompt},
            ],
            max_tokens=600,
            temperature=0.5,
        )
        return completion.choices[0].message.content.strip()
    except ImportError:
        logger.error("openai no instalado. Ejecuta: pip install openai")
        return _mock_response(prompt)
    except Exception as exc:
        logger.error(f"Error OpenAI API: {exc}")
        return "Hubo un problema al procesar tu consulta. Por favor intenta de nuevo en unos momentos."

def generate_response(prompt: str) -> str:
    logger.info(f"Generando respuesta con LLM_PROVIDER={LLM_PROVIDER}")
    if LLM_PROVIDER == "openai":
        return _openai_response(prompt)
    return _mock_response(prompt)
