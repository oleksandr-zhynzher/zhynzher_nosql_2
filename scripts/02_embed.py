# scripts/02_embed.py
"""
Крок 2. Кодуємо тексти статей моделлю allenai/specter2_base у векторні
представлення (ембеддинги) і зберігаємо їх у embeddings/embeddings.npy.

Текст для кодування формуємо як `title + " [SEP] " + abstract`: токен [SEP]
обов'язковий, бо SPECTER2 навчена приймати саме такий вхід (заголовок і анотація,
розділені спеціальним токеном).
"""
import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "embeddings.npy")
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64


def main() -> None:
    # 1. Завантажуємо датасет
    df = pd.read_parquet(INPUT_PARQUET)
    print(f"Завантажено записів: {len(df)}")

    # 2. Готуємо тексти: title + [SEP] + abstract
    texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

    # 3. Завантажуємо модель ембеддингів
    model = SentenceTransformer(MODEL_NAME)

    # 4. Кодуємо всі тексти (батчами, з прогресом, з нормалізацією)
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    # 5. Виводимо діагностику
    print(f"\nОброблено текстів: {embeddings.shape[0]}")
    print(f"Розмірність ембеддингів: {embeddings.shape[1]} (очікується 768)")
    print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.6f} (≈ 1.0)")

    # 6-7. Зберігаємо (директорію створюємо за потреби)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(OUTPUT_FILE, embeddings)
    print(f"\nЗбережено ембеддинги у {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
