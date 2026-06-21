# scripts/04_search.py
"""
Крок 4. Три типи пошуку за індексом Pinecone:
  (A) чистий семантичний пошук;
  (B) пошук із метаданими-фільтрами (рік, категорія);
  (C) порівняння метрик схожості (cosine / dot / L2) на локальних ембеддингах.
"""
import os
from datetime import datetime

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
EMBEDDINGS_FILE = "embeddings/embeddings.npy"
TOP_K = 5
RECENT_YEARS = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


def encode_query(query: str) -> np.ndarray:
    """Кодуємо текст запиту в нормалізований ембеддинг (як і документи)."""
    return model.encode([query], normalize_embeddings=True)[0]


def print_matches(matches) -> None:
    for rank, m in enumerate(matches, 1):
        md = m["metadata"]
        snippet = md["abstract"][:160].rstrip()
        print(f"  {rank}. [{m['score']:.3f}] {md['title']}")
        print(f"     {md['category']} | {int(md['year'])} | {snippet}…")


def semantic_search(query: str, top_k: int = TOP_K, flt: dict | None = None):
    qv = encode_query(query).tolist()
    res = index.query(
        vector=qv, top_k=top_k, include_metadata=True, filter=flt
    )
    return res["matches"]


def part_a_semantic() -> None:
    query = "teaching machines to recognize objects in pictures"
    print("\n" + "=" * 70)
    print("(A) ЧИСТИЙ СЕМАНТИЧНИЙ ПОШУК")
    print(f"Запит: {query!r}")
    print("=" * 70)
    print_matches(semantic_search(query))


def part_b_filtered() -> None:
    current_year = datetime.now().year
    print("\n" + "=" * 70)
    print("(B) ПОШУК ІЗ ФІЛЬТРАМИ")
    print("=" * 70)

    query = "reinforcement learning"
    flt_a = {
        "year": {"$gte": current_year - RECENT_YEARS},
        "category": {"$eq": "cs.LG"},
    }
    print(f"\nПриклад A — {query!r}, рік ≥ {current_year - RECENT_YEARS}, категорія cs.LG:")
    print_matches(semantic_search(query, flt=flt_a))

    flt_b = {"year": {"$lt": 2015}}
    print(f"\nПриклад B — {query!r}, статті до 2015 року (будь-яка категорія):")
    print_matches(semantic_search(query, flt=flt_b))


def part_c_metrics() -> None:
    query = "teaching machines to recognize objects in pictures"
    print("\n" + "=" * 70)
    print("(C) ПОРІВНЯННЯ МЕТРИК НА ЛОКАЛЬНИХ ЕМБЕДДИНГАХ")
    print(f"Запит: {query!r}")
    print("=" * 70)

    embeddings = np.load(EMBEDDINGS_FILE)
    q = encode_query(query)

    cosine = embeddings @ q  # для одиничних векторів cosine == dot product
    dot = embeddings @ q
    l2 = np.linalg.norm(embeddings - q, axis=1)

    top_cosine = np.argsort(-cosine)[:TOP_K]
    top_dot = np.argsort(-dot)[:TOP_K]
    top_l2 = np.argsort(l2)[:TOP_K]

    def show(name: str, idxs, scores, reverse: bool) -> None:
        print(f"\n{name}:")
        for rank, i in enumerate(idxs, 1):
            print(f"  {rank}. [{scores[i]:.4f}] {df.iloc[i]['title']}")

    show("Cosine similarity (більше = краще)", top_cosine, cosine, True)
    show("Dot product (більше = краще)", top_dot, dot, True)
    show("L2-distance (менше = краще)", top_l2, l2, False)

    print(f"\nТоп-5 cosine == топ-5 dot? {list(top_cosine) == list(top_dot)}")
    print(f"Топ-5 cosine == топ-5 L2?  {list(top_cosine) == list(top_l2)}")


def main() -> None:
    part_a_semantic()
    part_b_filtered()
    part_c_metrics()


if __name__ == "__main__":
    main()
