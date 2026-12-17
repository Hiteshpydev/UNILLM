"""Run page-level retrieval metrics on the ML golden dataset."""

import argparse
import csv
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = PROJECT_ROOT / "app"
DATASET_PATH = PROJECT_ROOT / "data" / "golden_dataset_ml_60qa.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
CACHE_PATH = Path(__file__).resolve().parent / ".retrieval_cache.json"
EVAL_SESSION_ID = "eval-ml-golden-v1"

sys.path.insert(0, str(APP_ROOT))

from retrieval.retriever import retrieve_chunks


def load_dataset() -> list[dict]:
    with DATASET_PATH.open(encoding="utf-8") as dataset_file:
        return [json.loads(line) for line in dataset_file if line.strip()]


def page_for_unit(unit: dict) -> int:
    """Resolve the single PDF page preserved on an indexed retrieval unit."""
    location = unit.get("location")
    locations = location if isinstance(location, list) else [location]
    pages = set()

    for item in locations:
        if not isinstance(item, dict):
            continue
        page = item.get("page")
        if page is None and item.get("type") == "page":
            page = item.get("number")
        if isinstance(page, int):
            pages.add(page)

    if len(pages) != 1:
        raise ValueError(
            "Each retrieved unit must resolve to exactly one PDF page; "
            f"found {sorted(pages)} in location {location!r}."
        )
    return pages.pop()


def summarize(rows: list[dict], group_by: str | None = None) -> dict:
    groups = defaultdict(list)
    for row in rows:
        key = row[group_by] if group_by else "ALL"
        groups[key].append(row)

    summary = {}
    for key, group in sorted(groups.items(), key=lambda item: str(item[0])):
        summary[str(key)] = {
            "n": len(group),
            "recall@5": round(statistics.mean(row["recall@5"] for row in group), 3),
            "recall@10": round(statistics.mean(row["recall@10"] for row in group), 3),
            "hit@5": round(statistics.mean(row["hit@5"] for row in group), 3),
            "hit@10": round(statistics.mean(row["hit@10"] for row in group), 3),
            "mrr": round(statistics.mean(row["rr"] for row in group), 3),
        }
    return summary


def cache_key(question: str, args: argparse.Namespace) -> str:
    settings = {
        "question": question,
        "session_id": EVAL_SESSION_ID,
        "dense_limit": args.dense_limit,
        "sparse_limit": args.sparse_limit,
        "candidate_limit": args.candidate_limit,
        "limit": 10,
        "rerank": not args.no_rerank,
    }
    encoded = json.dumps(settings, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-rerank", action="store_true", help="Evaluate RRF order without Jina reranking.")
    parser.add_argument("--dense-limit", type=int, default=30)
    parser.add_argument("--sparse-limit", type=int, default=30)
    parser.add_argument("--candidate-limit", type=int, default=20)
    args = parser.parse_args()

    if args.candidate_limit < 10:
        parser.error("--candidate-limit must be at least 10.")

    dataset = load_dataset()
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    rows = []

    for index, item in enumerate(dataset, start=1):
        key = cache_key(item["user_input"], args)
        units = cache.get(key)
        if units is None:
            units = retrieve_chunks(
                question=item["user_input"],
                session_id=EVAL_SESSION_ID,
                limit=10,
                dense_limit=args.dense_limit,
                sparse_limit=args.sparse_limit,
                candidate_limit=args.candidate_limit,
                rerank=not args.no_rerank,
            )
            cache[key] = units
            CACHE_PATH.write_text(
                json.dumps(cache, ensure_ascii=True),
                encoding="utf-8",
            )

        pages = [page_for_unit(unit) for unit in units]
        gold_pages = set(item["gold_pages"])
        first_gold_rank = next(
            (rank for rank, page in enumerate(pages, start=1) if page in gold_pages),
            None,
        )
        row = {
            "id": item["id"],
            "modality": item["modality"],
            "needs_visual": item["needs_visual"],
            "difficulty": item["difficulty"],
            "unit": item["unit"],
            "recall@5": len(gold_pages & set(pages[:5])) / len(gold_pages),
            "recall@10": len(gold_pages & set(pages[:10])) / len(gold_pages),
            "hit@5": float(bool(gold_pages & set(pages[:5]))),
            "hit@10": float(bool(gold_pages & set(pages[:10]))),
            "rr": 1 / first_gold_rank if first_gold_rank else 0.0,
            "retrieved_pages": pages,
        }
        rows.append(row)
        print(f"[{index}/{len(dataset)}] {item['id']} pages={pages[:10]}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_name = "rrf" if args.no_rerank else "reranked"
    summaries = {
        "overall": summarize(rows),
        "modality": summarize(rows, "modality"),
        "needs_visual": summarize(rows, "needs_visual"),
        "difficulty": summarize(rows, "difficulty"),
        "unit": summarize(rows, "unit"),
    }
    output = {
        "settings": {
            "reranked": not args.no_rerank,
            "dense_limit": args.dense_limit,
            "sparse_limit": args.sparse_limit,
            "candidate_limit": args.candidate_limit,
            "retrieval_limit": 10,
        },
        "summaries": summaries,
        "items": rows,
    }
    (RESULTS_DIR / f"retrieval_{run_name}.json").write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )
    with (RESULTS_DIR / f"retrieval_{run_name}.csv").open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "id", "modality", "needs_visual", "difficulty", "unit",
                "recall@5", "recall@10", "hit@5", "hit@10", "rr",
                "retrieved_pages",
            ],
        )
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["retrieved_pages"] = ";".join(map(str, row["retrieved_pages"]))
            writer.writerow(csv_row)

    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()