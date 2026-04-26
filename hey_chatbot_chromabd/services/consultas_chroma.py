"""
consultas_chroma.py
Pipeline completo: carga CSV → embeddings → clusters KMeans → indexa en ChromaDB.

CUÁNDO SE CORRE:
    Una sola vez (o cuando el dataset cambie).
    Genera/actualiza la carpeta chroma_data/ que usa la app Flask.

CÓMO SE CORRE:
    cd hey_chatbot_chromabd/
    python services/consultas_chroma.py

REQUIERE:
    dataset_50k_anonymized.csv  en el directorio donde se ejecuta el script.
    Las dependencias de requirements.txt instaladas.
"""

import os
import warnings
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import chromadb
from chromadb.config import Settings

warnings.filterwarnings("ignore")

# ── Configuración ──────────────────────────────────────────────────────────────
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "hey_conversaciones")
CHROMA_PATH     = os.getenv("CHROMA_PATH", "./chroma_data")
CSV_PATH        = os.getenv("CSV_PATH", "dataset_50k_anonymized.csv")
N_CLUSTERS      = 10
BATCH_SIZE      = 500


# ══════════════════════════════════════════════════════════════════════════════
# CELDA 1 — Preparación de datos
# ══════════════════════════════════════════════════════════════════════════════

def cargar_y_preparar(csv_path: str = CSV_PATH) -> pd.DataFrame:
    """
    Carga el CSV, filtra canal texto y reconstruye conversaciones
    en formato 'Usuario: ...\nAsistente: ...'
    """
    df = pd.read_csv(csv_path)
    df = df[df["channel_source"] == 1].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
    df = df.sort_values(["conv_id", "date"])

    print(f"Filas tras filtrar canal texto: {len(df)}")
    print(f"Conversaciones únicas:          {df['conv_id'].nunique()}")

    # Reconstruir conversaciones completas
    def rebuild_conversation(group: pd.DataFrame) -> str:
        turns = []
        for _, row in group.iterrows():
            turns.append(f"Usuario: {str(row['input']).strip()}")
            turns.append(f"Asistente: {str(row['output']).strip()}")
        return "\n".join(turns)

    convs_grouped = (
        df.groupby("conv_id", group_keys=False)
        .apply(rebuild_conversation)
        .reset_index()
        .rename(columns={0: "texto_completo"})
    )

    meta = (
        df.groupby("conv_id")
        .agg(
            user_id    = ("user_id", "first"),
            num_turnos = ("input",   "count"),
            fecha      = ("date",    "first"),
        )
        .reset_index()
    )

    convs_doc = convs_grouped.merge(meta, on="conv_id")
    print(f"\nDocumentos a indexar: {len(convs_doc)}")
    return convs_doc


# ══════════════════════════════════════════════════════════════════════════════
# CELDA 2 — Embeddings
# ══════════════════════════════════════════════════════════════════════════════

def generar_embeddings(convs_doc: pd.DataFrame):
    """Genera embeddings normalizados con el mismo modelo que usa embedding_service.py"""
    print("\nCargando modelo de embeddings...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Generando embeddings...")
    embeddings = model.encode(
        convs_doc["texto_completo"].tolist(),
        batch_size           = 64,
        show_progress_bar    = True,
        normalize_embeddings = True,   # igual que embedding_service.py
    )
    print(f"Shape embeddings: {embeddings.shape}")
    return embeddings


# ══════════════════════════════════════════════════════════════════════════════
# CELDA 3 — Clusters KMeans
# ══════════════════════════════════════════════════════════════════════════════

def asignar_clusters(convs_doc: pd.DataFrame, embeddings) -> tuple[pd.DataFrame, KMeans]:
    """Entrena KMeans y asigna cluster a cada conversación."""
    print(f"\nEntrenando KMeans con {N_CLUSTERS} clusters...")
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init="auto")
    kmeans.fit(embeddings)

    convs_doc = convs_doc.copy()
    convs_doc["cluster"] = kmeans.labels_

    print(f"Clusters asignados:")
    print(convs_doc["cluster"].value_counts().sort_index())
    return convs_doc, kmeans


# ══════════════════════════════════════════════════════════════════════════════
# CELDA 4 — Indexación en ChromaDB
# ══════════════════════════════════════════════════════════════════════════════

def indexar_en_chroma(convs_doc: pd.DataFrame, embeddings) -> chromadb.Collection:
    """
    Indexa todas las conversaciones en ChromaDB (upsert — es seguro re-ejecutar).
    Crea la carpeta chroma_data/ automáticamente si no existe.
    """
    chroma_client = chromadb.PersistentClient(
        path     = CHROMA_PATH,
        settings = Settings(anonymized_telemetry=False),
    )

    collection = chroma_client.get_or_create_collection(
        name     = COLLECTION_NAME,
        metadata = {"hnsw:space": "cosine"},
    )

    print(f"\nColección '{COLLECTION_NAME}' — docs previos: {collection.count()}")

    total = 0
    for i in range(0, len(convs_doc), BATCH_SIZE):
        chunk  = convs_doc.iloc[i : i + BATCH_SIZE]
        embeds = embeddings[i : i + BATCH_SIZE]

        collection.upsert(
            ids        = chunk["conv_id"].astype(str).tolist(),
            embeddings = embeds.tolist(),
            documents  = chunk["texto_completo"].tolist(),
            metadatas  = [
                {
                    "conv_id":    str(row["conv_id"]),
                    "user_id":    str(row["user_id"]),
                    "num_turnos": int(row["num_turnos"]),
                    "cluster":    int(row["cluster"]),
                    "fecha":      str(row["fecha"])[:10] if pd.notna(row["fecha"]) else "",
                }
                for _, row in chunk.iterrows()
            ],
        )
        total += len(chunk)
        print(f"  Lote {i // BATCH_SIZE + 1}: {len(chunk)} conversaciones insertadas")

    print(f"\n✅ Indexación completa — {total} conversaciones en '{COLLECTION_NAME}'")
    print(f"   Total en ChromaDB: {collection.count()}")
    return collection


# ══════════════════════════════════════════════════════════════════════════════
# CELDA 5 — Función buscar()
# ══════════════════════════════════════════════════════════════════════════════

def buscar(
    query:      str,
    collection: chromadb.Collection,
    model:      SentenceTransformer,
    top_k:      int = 3,
    user_id:    str = None,
    min_turnos: int = None,
    cluster_id: int = None,
) -> list[dict]:
    """
    Busca conversaciones semánticamente similares al query en ChromaDB.

    Args:
        query      — texto a buscar
        collection — colección ChromaDB ya conectada
        model      — modelo SentenceTransformer ya cargado
        top_k      — cuántos resultados devolver
        user_id    — filtrar por usuario (ej. "USR-00042")
        min_turnos — solo conversaciones con al menos N turnos
        cluster_id — solo conversaciones del cluster KMeans especificado

    Returns:
        Lista de dicts con conv_id, user_id, num_turnos, cluster,
        texto_completo y score (similitud coseno: 1=idéntico, 0=opuesto)
    """
    q_emb = model.encode([query], normalize_embeddings=True).tolist()

    # Construir filtro where
    condiciones = []
    if user_id:
        condiciones.append({"user_id": {"$eq": user_id}})
    if min_turnos is not None:
        condiciones.append({"num_turnos": {"$gte": min_turnos}})
    if cluster_id is not None:
        condiciones.append({"cluster": {"$eq": cluster_id}})

    if not condiciones:
        where = None
    elif len(condiciones) == 1:
        where = condiciones[0]
    else:
        where = {"$and": condiciones}

    n = min(top_k, collection.count())
    results = collection.query(
        query_embeddings = q_emb,
        n_results        = n,
        where            = where,
        include          = ["documents", "metadatas", "distances"],
    )

    print(f"\n🔍 Query: '{query}'")
    if where:
        print(f"   Filtro: {where}")
    print("─" * 60)

    hits = []
    for doc_id, doc, meta, dist in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        similitud = round(1 - dist, 4)
        print(f"\nconv_id   : {meta.get('conv_id', doc_id)}")
        print(f"user_id   : {meta.get('user_id', '?')}")
        print(f"turnos    : {meta.get('num_turnos', '?')}")
        print(f"cluster   : {meta.get('cluster', '?')}")
        print(f"similitud : {similitud}")
        print(f"\n{doc[:600]}")
        print("─" * 60)

        hits.append({
            "conv_id":        meta.get("conv_id", doc_id),
            "user_id":        meta.get("user_id", ""),
            "num_turnos":     meta.get("num_turnos", 0),
            "cluster":        meta.get("cluster", -1),
            "texto_completo": doc,
            "score":          similitud,
        })

    return hits


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — ejecuta el pipeline completo de indexación
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("Pipeline de indexación: CSV → Embeddings → ChromaDB")
    print("=" * 60)

    # 1. Preparar datos
    convs_doc = cargar_y_preparar(CSV_PATH)

    # 2. Embeddings
    embeddings = generar_embeddings(convs_doc)

    # 3. Clusters
    convs_doc, kmeans = asignar_clusters(convs_doc, embeddings)

    # 4. Indexar en ChromaDB
    collection = indexar_en_chroma(convs_doc, embeddings)

    print("\n✅ ¡Listo! La base de datos Chroma está en:", CHROMA_PATH)
    print("   Ahora puedes correr la app Flask con: python app.py")

    # 5. Prueba rápida de búsqueda (opcional)
    print("\n" + "=" * 60)
    print("Prueba de búsqueda rápida:")
    print("=" * 60)

    from sentence_transformers import SentenceTransformer as ST
    model_test = ST(EMBEDDING_MODEL)

    buscar(
        "¿Cómo puedo diferir una compra en mi tarjeta de crédito?",
        collection = collection,
        model      = model_test,
        top_k      = 3,
    )