"""
indexar_datos.py
Script para cargar las conversaciones del dataset real de Hey Banco
a ChromaDB, UNA VEZ que ya tengan los clusters de KMeans.

El CSV debe tener estas columnas (las mismas que genera el script original):
    conv_id, user_id, texto_completo, num_turnos, cluster

Ejecutar desde la carpeta raíz del proyecto
"""

import argparse
import logging
import sys
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Indexar conversaciones Hey Banco en ChromaDB")
    parser.add_argument("--csv",    required=True,  help="Ruta al CSV con conversaciones y clusters")
    parser.add_argument("--reset",  action="store_true", help="Borrar colección existente antes de indexar")
    parser.add_argument("--batch",  type=int, default=200, help="Tamaño de lote para inserción (default: 200)")
    args = parser.parse_args()

    # Cargar .env
    from dotenv import load_dotenv
    load_dotenv()

    # Imports del proyecto
    from services.chroma_service    import _get_collection, insert_batch, collection_count
    from services.embedding_service import get_embeddings_batch

    # Reset opcional
    if args.reset:
        import chromadb, os
        client = chromadb.PersistentClient(path=os.getenv("CHROMA_PATH", "./chroma_data"))
        col_name = os.getenv("COLLECTION_NAME", "hey_conversaciones")
        try:
            client.delete_collection(col_name)
            logger.info(f"Colección '{col_name}' eliminada.")
        except Exception:
            pass

    # Leer CSV
    logger.info(f"Cargando CSV: {args.csv}")
    try:
        df = pd.read_csv(args.csv)
    except FileNotFoundError:
        logger.error(f"No se encontró el archivo: {args.csv}")
        sys.exit(1)

    # Validar columnas requeridas
    required = {"conv_id", "user_id", "texto_completo", "num_turnos", "cluster"}
    missing  = required - set(df.columns)
    if missing:
        logger.error(f"Al CSV le faltan columnas: {missing}")
        logger.error(f"Columnas encontradas: {list(df.columns)}")
        sys.exit(1)

    df = df.dropna(subset=["texto_completo", "conv_id", "user_id"])
    logger.info(f"Filas válidas a indexar: {len(df)}")

    # Procesar en lotes
    total = 0
    for start in range(0, len(df), args.batch):
        chunk = df.iloc[start : start + args.batch]
        textos  = chunk["texto_completo"].tolist()

        logger.info(f"Generando embeddings para lote {start // args.batch + 1} ({len(textos)} docs)...")
        vectors = get_embeddings_batch(textos)

        records = [
            {
                "conv_id":        str(row["conv_id"]),
                "vector":         vectors[i],
                "texto_completo": str(row["texto_completo"]),
                "user_id":        str(row["user_id"]),
                "num_turnos":     int(row.get("num_turnos", 0)),
                "cluster_id":     int(row.get("cluster", -1)),
            }
            for i, (_, row) in enumerate(chunk.iterrows())
        ]

        insert_batch(records)
        total += len(records)
        logger.info(f"Lote insertado. Total acumulado: {total}")

    logger.info(f"\nIndexación completa: {total} conversaciones en ChromaDB")
    logger.info(f"   Total en colección: {collection_count()}")


if __name__ == "__main__":
    main()
