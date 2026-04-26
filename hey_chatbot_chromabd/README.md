# Hey Chatbot MVP — Hey Banco Datathon 2026

Chatbot financiero personalizado con **RAG adaptativo** sobre Milvus.  
Stack: Flask · sentence-transformers · Milvus Lite · Vanilla JS

---

## Arquitectura

```
POST /api/chat
  │
  ├─ 1. get_embedding(message)          → embedding_service.py
  ├─ 2. get_user_cluster(user_id)       → milvus_service.py
  ├─ 3. search_similar(vector, filters) → milvus_service.py
  ├─ 4. build_prompt(...)               → prompt_builder.py
  └─ 5. generate_response(prompt)       → llm_service.py
```

### Estructura de carpetas

```
hey_chatbot/
├── app.py                        # Entrypoint Flask
├── mock_data.py                  # Seed de datos de prueba en Milvus
├── .env                          # Variables de entorno
├── requirements.txt
│
├── routes/
│   └── chat.py                   # Blueprint POST /api/chat
│
├── services/
│   ├── embedding_service.py      # sentence-transformers (paraphrase-multilingual-MiniLM-L12-v2)
│   ├── milvus_service.py         # MilvusClient: insertar y buscar vectores
│   ├── prompt_builder.py         # Prompt dinámico RAG + perfiles de cluster
│   └── llm_service.py            # Mock o OpenAI GPT-4o
│
├── templates/
│   └── index.html                # Frontend chat (vanilla JS)
│
└── static/                       # CSS/JS adicional (vacío en MVP)
```

---

## Instalación

### 1. Clonar / descomprimir el proyecto

```bash
cd hey_chatbot
```

### 2. Crear entorno virtual

```bash
python -m venv venv
source venv/bin/activate          # Linux/macOS
# venv\Scripts\activate           # Windows
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

> El modelo `paraphrase-multilingual-MiniLM-L12-v2` se descarga automáticamente la primera vez (~90 MB).

### 4. Configurar variables de entorno

Edita `.env` según tus necesidades:

```env
# Modo sin API (por defecto)
LLM_PROVIDER=mock

# Para usar OpenAI GPT-4o real
# LLM_PROVIDER=openai
# OPENAI_API_KEY=sk-...
```

### 5. Arrancar el servidor

```bash
python app.py
```

Abre http://localhost:5000 en tu navegador.

---

## Cómo funciona el RAG

1. El usuario escribe un mensaje en el chat.
2. Se genera su embedding con `paraphrase-multilingual-MiniLM-L12-v2` (mismo modelo del script original).
3. Se recupera el `cluster_id` del usuario desde Milvus (basado en sus conversaciones previas).
4. Se buscan las 3 conversaciones más similares en Milvus, filtradas por `user_id` y `cluster`.
5. Se construye un prompt que incluye:
   - Perfil del cluster (Ahorrador Cauteloso, Premium Activo, Nuevo Digital, etc.)
   - Features financieras del usuario (ingreso, score buró, utilización, etc.)
   - Contexto recuperado (conversaciones similares del historial)
   - Historial de la sesión actual
6. Se envía al LLM (mock o OpenAI).

---

## Integración con datos reales

### Indexar conversaciones del dataset original

```python
# Basado en el script SCRIPT_COMPLETO_BANCO.py
from services.milvus_service import ensure_collection, insert_batch
from services.embedding_service import get_embeddings_batch
import pandas as pd

# 1. Cargar el CSV generado por el script
df = pd.read_csv("conversaciones_agrupadas.csv")

# 2. Generar embeddings
vectors = get_embeddings_batch(df["texto_completo"].tolist())

# 3. Insertar en Milvus
records = [
    {
        "id":             i,
        "vector":         vectors[i],
        "texto_completo": row["texto_completo"],
        "conv_id":        row["conv_id"],
        "user_id":        row["user_id"],
        "num_turnos":     int(row["num_turnos"]),
        "cluster":        int(row["cluster"]),  # de KMeans
    }
    for i, (_, row) in enumerate(df.iterrows())
]

insert_batch(records)
```

### Esquema de la colección Milvus

| Campo          | Tipo   | Descripción                          |
|----------------|--------|--------------------------------------|
| id             | int    | ID único del documento               |
| vector         | float[] | Embedding 384-dim normalizado        |
| texto_completo | str    | Conversación reconstruida            |
| conv_id        | str    | ID de conversación original          |
| user_id        | str    | ID del usuario (ej. "USR-00042")     |
| num_turnos     | int    | Número de turnos en la conversación  |
| cluster        | int    | Cluster KMeans (0-9)                 |

---

## API

### POST /api/chat

**Body:**
```json
{
  "user_id": "USR-00042",
  "message": "¿Cómo puedo diferir una compra en mi tarjeta?"
}
```

**Response:**
```json
{
  "response": "Puedes diferir desde la app en Tarjetas → selecciona el cargo → Diferir...",
  "cluster_id": 1,
  "hits": 3
}
```

### DELETE /api/chat/history/{user_id}

Limpia el historial de sesión del usuario.

---

## Perfiles de Cluster

| Cluster | Nombre              | Tono                  |
|---------|---------------------|-----------------------|
| 0       | Ahorrador Cauteloso | Formal y tranquilizador |
| 1       | Usuario Premium Activo | Ejecutivo y conciso  |
| 2       | Nuevo Digital       | Amigable y didáctico  |
| 3       | Receptor de Remesas | Cercano y simple      |
| 4       | Inversor Moderado   | Profesional, orientado a datos |
| 5-9     | Perfil General      | Neutro y servicial    |

---

## Activar LLM real (OpenAI)

```bash
pip install openai
```

En `.env`:
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-tu-api-key-aqui
```

---

## Dependencias principales

| Paquete             | Versión  | Uso                                |
|---------------------|----------|------------------------------------|
| flask               | 3.0.3    | Backend web                        |
| flask-cors          | 4.0.1    | CORS para desarrollo               |
| python-dotenv       | 1.0.1    | Variables de entorno               |
| sentence-transformers | 3.0.1  | Embeddings multilingüe             |
| pymilvus            | 2.4.4    | Base de datos vectorial            |
| numpy               | 1.26.4   | Operaciones numéricas              |
