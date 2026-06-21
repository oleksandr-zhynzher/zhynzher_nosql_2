# scripts/03_load_to_pinecone.py
"""
Крок 3. Створюємо індекс у Pinecone (якщо ще немає) і завантажуємо туди
ембеддинги статей разом із метаданими — батчами по 200 векторів.

Чому abstract обрізається до 500 символів?
Pinecone обмежує сумарний розмір метаданих одного вектора до 40 KB. Повний текст
анотації зберігаємо окремо (у parquet) і підтягуємо за ID після пошуку.
"""
import os
import time

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200  # Pinecone рекомендує батчі до 200 векторів
METRIC = "cosine"  # ембеддинги нормалізовані → cosine (еквівалентно dot product)

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])


def ensure_index() -> None:
    """Створюємо serverless-індекс, якщо він ще не існує, і чекаємо готовності."""
    existing = [idx["name"] for idx in pc.list_indexes()]
    if INDEX_NAME not in existing:
        print(f"Створюємо індекс '{INDEX_NAME}' (dim={VECTOR_DIM}, metric={METRIC})…")
        pc.create_index(
            name=INDEX_NAME,
            dimension=VECTOR_DIM,
            metric=METRIC,
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    else:
        print(f"Індекс '{INDEX_NAME}' вже існує.")

    # Чекаємо, поки індекс стане готовим
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        time.sleep(1)
    print(f"Індекс '{INDEX_NAME}' готовий.")


def build_metadata(row: pd.Series) -> dict:
    """Метадані вектора (обрізаємо текстові поля під ліміт 40 KB Pinecone)."""
    return {
        "arxiv_id": str(row["id"]),
        "title": str(row["title"]),
        "abstract": str(row["abstract"])[:500],
        "authors": str(row["authors"])[:200],
        "year": int(row["year"]),
        "category": str(row["category"]),
    }


def main() -> None:
    ensure_index()
    index = pc.Index(INDEX_NAME)

    df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
    embeddings = np.load(INPUT_EMBEDDINGS)
    assert len(df) == len(embeddings), "Кількість записів і ембеддингів не збігається"
    print(f"Готуємо до завантаження {len(df)} векторів…")

    for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Upsert у Pinecone"):
        end = min(start + BATCH_SIZE, len(df))
        vectors = []
        for i in range(start, end):
            vectors.append(
                {
                    "id": f"paper_{i}",
                    "values": embeddings[i].tolist(),
                    "metadata": build_metadata(df.iloc[i]),
                }
            )
        index.upsert(vectors=vectors)

    # Pinecone оновлює статистику з невеликою затримкою
    time.sleep(5)
    stats = index.describe_index_stats()
    print(f"\nЗагальна кількість векторів в індексі: {stats['total_vector_count']}")


if __name__ == "__main__":
    main()
