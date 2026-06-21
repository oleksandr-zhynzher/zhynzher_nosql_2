# scripts/05_chunking.py
"""
Крок 5. Chunking: розбиваємо найдовші анотації двома стратегіями, кодуємо чанки
й завантажуємо в окремі індекси Pinecone (arxiv-chunks-fixed і
arxiv-chunks-semantic), після чого виконуємо пошук по частинах тексту.

Стратегії:
  • Fixed-size — фіксована кількість слів із невеликим перекриттям (overlap).
  • Semantic   — об'єднуємо цілі речення, поки не досягнемо ліміту слів, щоб не
                 розривати думку посеред речення.
"""
import os
import re
import time

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
N_PAPERS = 30          # скільки найдовших анотацій беремо
FIXED_SIZE = 50        # слів у чанку (fixed-size)
FIXED_OVERLAP = 10     # перекриття у словах
SEMANTIC_MAX = 60      # макс. слів у семантичному чанку
BATCH_SIZE = 200

INDEX_FIXED = "arxiv-chunks-fixed"
INDEX_SEMANTIC = "arxiv-chunks-semantic"
TEST_QUERIES = [
    "deep learning for natural language processing",
    "properties of quantum systems",
]

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


def fixed_chunks(text: str, size: int = FIXED_SIZE, overlap: int = FIXED_OVERLAP):
    """Розбиття на чанки фіксованої довжини у словах із перекриттям."""
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunk = words[start : start + size]
        if chunk:
            chunks.append(" ".join(chunk))
        if start + size >= len(words):
            break
    return chunks


def semantic_chunks(text: str, max_words: int = SEMANTIC_MAX):
    """Об'єднуємо речення в чанк, поки не перевищимо max_words."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current, count = [], [], 0
    for sent in sentences:
        w = len(sent.split())
        if count + w > max_words and current:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(sent)
        count += w
    if current:
        chunks.append(" ".join(current))
    return chunks


def ensure_index(name: str) -> None:
    existing = [idx["name"] for idx in pc.list_indexes()]
    if name not in existing:
        print(f"Створюємо індекс '{name}'…")
        pc.create_index(
            name=name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    while not pc.describe_index(name).status["ready"]:
        time.sleep(1)


def build_and_upload(index_name: str, chunker, papers: pd.DataFrame) -> int:
    """Будуємо чанки для всіх статей, кодуємо й завантажуємо в індекс."""
    ensure_index(index_name)
    index = pc.Index(index_name)

    records = []  # (id, chunk_text, metadata)
    for pos, row in papers.iterrows():
        chunks = chunker(row["abstract"])
        for n, chunk_text in enumerate(chunks):
            records.append(
                (
                    f"{index_name}_{pos}_{n}",
                    chunk_text,
                    {
                        "arxiv_id": str(row["id"]),
                        "title": str(row["title"]),
                        "text": chunk_text[:500],
                        "chunk_no": n,
                        "year": int(row["year"]),
                        "category": str(row["category"]),
                    },
                )
            )

    texts = [r[1] for r in records]
    embeddings = model.encode(
        texts, batch_size=64, show_progress_bar=True,
        normalize_embeddings=True, convert_to_numpy=True,
    )

    for start in tqdm(range(0, len(records), BATCH_SIZE), desc=f"Upsert → {index_name}"):
        batch = records[start : start + BATCH_SIZE]
        vectors = [
            {"id": rid, "values": embeddings[start + k].tolist(), "metadata": md}
            for k, (rid, _txt, md) in enumerate(batch)
        ]
        index.upsert(vectors=vectors)

    print(f"  {index_name}: завантажено {len(records)} чанків")
    return len(records)


def search_chunks(index_name: str, query: str, top_k: int = 5) -> None:
    index = pc.Index(index_name)
    qv = model.encode([query], normalize_embeddings=True)[0].tolist()
    res = index.query(vector=qv, top_k=top_k, include_metadata=True)
    for rank, m in enumerate(res["matches"], 1):
        md = m["metadata"]
        print(f"  {rank}. [{m['score']:.3f}] {md['title']} (чанк #{int(md['chunk_no'])})")
        print(f"     …{md['text'][:140].rstrip()}…")


def main() -> None:
    # 1. Вибираємо 30 статей із найдовшими анотаціями
    lengths = df["abstract"].str.split().str.len()
    longest = df.loc[lengths.sort_values(ascending=False).head(N_PAPERS).index]
    print(f"Обрано {len(longest)} статей із найдовшими анотаціями "
          f"({lengths.loc[longest.index].min()}–{lengths.loc[longest.index].max()} слів).")

    # 2-5. Будуємо чанки двома стратегіями та завантажуємо в окремі індекси
    print("\n--- Fixed-size chunking ---")
    n_fixed = build_and_upload(INDEX_FIXED, fixed_chunks, longest)
    print("\n--- Semantic chunking ---")
    n_semantic = build_and_upload(INDEX_SEMANTIC, semantic_chunks, longest)

    print(f"\nЧанків усього: fixed={n_fixed}, semantic={n_semantic}")
    time.sleep(5)  # даємо індексам оновити статистику

    # 6. Пошук по чанках
    for query in TEST_QUERIES:
        print("\n" + "=" * 70)
        print(f"Запит: {query!r}")
        print("=" * 70)
        print("\n[fixed-size]")
        search_chunks(INDEX_FIXED, query)
        print("\n[semantic]")
        search_chunks(INDEX_SEMANTIC, query)


if __name__ == "__main__":
    main()
