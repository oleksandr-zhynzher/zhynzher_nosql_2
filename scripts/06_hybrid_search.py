# scripts/06_hybrid_search.py
"""
Крок 6. Гібридний пошук: поєднуємо лексичний BM25 і семантичний (векторний)
пошук через Reciprocal Rank Fusion (RRF).

RRF score(d) = Σ 1 / (k + rank_i(d)), де rank_i — позиція документа d у списку
i-го методу (1-based), а k згладжує внесок нижчих позицій (стандартно k=60).
"""
import os
import re

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10       # беремо ширше, щоб RRF міг переранжувати
RRF_K = 60
SHOW = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


# 1. Локальний BM25-індекс за заголовками + анотаціями всіх статей
print("Будуємо BM25-індекс…")
corpus = [tokenize(f"{t} {a}") for t, a in zip(df["title"], df["abstract"])]
bm25 = BM25Okapi(corpus)


def bm25_search(query: str, top_k: int = TOP_K) -> list[int]:
    """Повертає позиції документів, відсортовані за BM25-скором."""
    scores = bm25.get_scores(tokenize(query))
    return list(np.argsort(-scores)[:top_k])


def vector_search(query: str, top_k: int = TOP_K) -> list[int]:
    """Повертає позиції документів за векторною схожістю (Pinecone)."""
    qv = model.encode([query], normalize_embeddings=True)[0].tolist()
    res = index.query(vector=qv, top_k=top_k, include_metadata=False)
    return [int(m["id"].split("_")[1]) for m in res["matches"]]


def reciprocal_rank_fusion(rank_lists, k: int = RRF_K, top_k: int = SHOW):
    """Зливаємо кілька ранжованих списків у один за формулою RRF."""
    scores: dict[int, float] = {}
    for ranked in rank_lists:
        for rank, doc in enumerate(ranked, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda x: -x[1])
    return ordered[:top_k]


def hybrid_search(query: str, top_k: int = SHOW):
    bm25_list = bm25_search(query)
    vector_list = vector_search(query)
    return reciprocal_rank_fusion([bm25_list, vector_list], top_k=top_k), set(
        bm25_list[:SHOW]
    ), set(vector_list[:SHOW])


def show_docs(positions, scores=None) -> None:
    for rank, pos in enumerate(positions, 1):
        row = df.iloc[pos]
        extra = f" [RRF={scores[rank - 1]:.4f}]" if scores is not None else ""
        print(f"  {rank}. {row['title']}{extra}")
        print(f"     {row['category']} | {row['year']}")


def run_query(query: str) -> None:
    print("\n" + "=" * 78)
    print(f"ЗАПИТ: {query!r}")
    print("=" * 78)

    bm25_list = bm25_search(query)
    vector_list = vector_search(query)
    fused, bm25_top, vec_top = hybrid_search(query)

    print("\n[BM25] топ-5:")
    show_docs(bm25_list[:SHOW])
    print("\n[Vector] топ-5:")
    show_docs(vector_list[:SHOW])
    print("\n[Hybrid RRF] топ-5:")
    fused_positions = [d for d, _ in fused]
    fused_scores = [s for _, s in fused]
    show_docs(fused_positions, fused_scores)

    # Документи, унікальні для гібрида (немає в топ-5 жодного окремого методу)
    only_hybrid = [p for p in fused_positions if p not in bm25_top and p not in vec_top]
    if only_hybrid:
        print("\n  ↳ Нові у гібриді (не входили в топ-5 BM25 чи Vector):")
        for p in only_hybrid:
            print(f"     • {df.iloc[p]['title']}")


def main() -> None:
    queries = [
        "BERT fine-tuning",                                      # точний термін
        "Yann LeCun convolutional networks",                     # ім'я автора
        "making computers understand human emotions from text",  # перефразування
    ]
    for q in queries:
        run_query(q)


if __name__ == "__main__":
    main()
