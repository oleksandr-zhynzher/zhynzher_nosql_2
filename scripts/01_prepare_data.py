# scripts/01_prepare_data.py
"""
Крок 1. Читаємо JSONL-датасет arXiv, чистимо і зберігаємо підмножину в parquet.

Особливість: замість «перших N рядків» (а це лише статті 2007 року, переважно
hep-ph) застосовуємо РЕЗЕРВУАРНУ ВИБІРКУ (reservoir sampling) по всьому файлу з
фіксованим seed. Так отримуємо рівномірний випадковий зріз по всіх ~2.7 млн
статей — із природним розподілом за роками й категоріями (включно зі свіжими
cs.LG / cs.CL), що робить демо-запити (BERT, reinforcement learning, фільтри за
роками) осмисленими.
"""
import json
import os
import random

import pandas as pd
from tqdm import tqdm

INPUT_FILE = "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = "data/arxiv_subset.parquet"
MAX_RECORDS = 10_000
SEED = 42

os.makedirs("data", exist_ok=True)


def clean_text(text: str) -> str:
    """Схлопуємо будь-які пробільні символи (зокрема реальні \\n) в один пробіл."""
    return " ".join(text.split())


def extract_year(paper: dict) -> int:
    """
    Беремо рік із першої версії статті — це дата публікації на arXiv.
    update_date — дата останнього оновлення, вона може бути на роки пізніше.
    Формат created: "Mon, 2 Apr 2007 19:18:42 GMT"
    """
    try:
        versions = paper.get("versions", [])
        if versions:
            created = versions[0]["created"]  # "Mon, 2 Apr 2007 19:18:42 GMT"
            return int(created.split()[3])
    except (IndexError, ValueError, KeyError):
        pass
    return int(paper.get("update_date", "2000-01-01")[:4])


def format_authors(paper: dict) -> str:
    """
    authors_parsed — структурований список [["Прізвище", "Ініціали", ""]].
    Збираємо у читабельний рядок "Прізвище І., Прізвище І."
    Якщо authors_parsed відсутній — беремо сирий рядок authors.
    """
    parsed = paper.get("authors_parsed", [])
    if parsed:
        parts = []
        for entry in parsed[:10]:  # не більше 10 авторів
            last = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last} {first}".strip())
        return ", ".join(parts)
    return clean_text(paper.get("authors", ""))


def build_record(paper: dict) -> dict | None:
    """Перетворюємо сирий JSON-об'єкт у чистий запис або None, якщо некоректний."""
    abstract = clean_text(paper.get("abstract", ""))
    title = clean_text(paper.get("title", ""))

    # Пропускаємо записи без анотації або заголовка
    if not abstract or not title:
        return None

    # categories може містити кілька категорій через пробіл: "cs.LG cs.AI"
    # Беремо першу як основну
    categories_raw = paper.get("categories", "unknown")
    primary_category = categories_raw.split()[0] if categories_raw else "unknown"

    return {
        "id": paper["id"],
        "title": title,
        "abstract": abstract,
        "authors": format_authors(paper),
        "year": extract_year(paper),
        "category": primary_category,
    }


def main() -> None:
    random.seed(SEED)
    reservoir: list[dict] = []
    seen_valid = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Резервуарна вибірка"):
            line = line.strip()
            if not line:
                continue
            try:
                paper = json.loads(line)
            except json.JSONDecodeError:
                continue

            record = build_record(paper)
            if record is None:
                continue

            # Алгоритм reservoir sampling (Algorithm R)
            if len(reservoir) < MAX_RECORDS:
                reservoir.append(record)
            else:
                j = random.randint(0, seen_valid)
                if j < MAX_RECORDS:
                    reservoir[j] = record
            seen_valid += 1

    df = pd.DataFrame(reservoir)

    print(f"\nЗавантажено статей: {len(df)} (з {seen_valid} валідних у файлі)")
    print("\nРозподіл за категоріями (топ-10):")
    print(df["category"].value_counts().head(10))
    print("\nРозподіл за роками (останні 10):")
    print(df["year"].value_counts().sort_index().tail(10))
    print(f"\nДіапазон років: {df['year'].min()}–{df['year'].max()}")
    print("\nПриклад запису:")
    print(df.iloc[0].to_dict())

    df.to_parquet(OUTPUT_FILE, index=False)
    print(f"\nЗбережено в {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
