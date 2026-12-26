"""Evaluate cached RAG answers and write results to the generation workbook."""

import argparse
import asyncio
import hashlib
import json
import mimetypes
import os
import re
import shutil
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv
from google.genai.errors import APIError as GeminiAPIError
from openai import APIError, AsyncOpenAI
from PIL import Image, UnidentifiedImageError
from ragas import __version__ as RAGAS_VERSION
from ragas.llms import llm_factory
from ragas.metrics.collections import MultiModalFaithfulness, MultiModalRelevance
from ragas.prompt import multi_modal_prompt as image_policy
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "golden_dataset_ml_60qa.jsonl"
RETRIEVAL_CACHE_PATH = EVAL_DIR / ".retrieval_cache.json"
GENERATION_CACHE_PATH = EVAL_DIR / ".generation_pilot_cache.json"
GENERATION_WORKBOOK_PATH = EVAL_DIR / "result_generation.xlsx"
IMAGE_DIR = EVAL_DIR / "images"
PILOT_IDS = ("ML-033", "ML-046", "ML-056")
EVAL_SESSION_ID = "eval-ml-golden-v1"
JUDGE_PROVIDER = "Azure OpenAI-compatible"
IMAGE_SUFFIXES = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"}
HEADERS = (
    "ID",
    "Modality",
    "Needs visual",
    "Question",
    "Generated answer",
    "Reference",
    "Retrieved pages (top 5)",
    "Retrieved context types",
    "Generator model",
    "Source count",
    "Faithfulness",
    "Faithfulness reason",
    "Relevance",
    "Relevance reason",
    "Status",
    "Error",
    "Evaluated at",
)

load_dotenv(PROJECT_ROOT / ".env")
sys.path.insert(0, str(PROJECT_ROOT))

from app.generation.generator import GEMINI_MODEL, generate_answer


def cache_key(question: str) -> str:
    settings = {
        "question": question,
        "session_id": EVAL_SESSION_ID,
        "dense_limit": 30,
        "sparse_limit": 30,
        "candidate_limit": 20,
        "limit": 10,
        "rerank": True,
    }
    return hashlib.sha256(
        json.dumps(settings, sort_keys=True).encode("utf-8")
    ).hexdigest()


def units_for(item: dict, retrieval_cache: dict) -> list[dict]:
    units = retrieval_cache.get(cache_key(item["user_input"]), [])[:5]
    if not units:
        raise ValueError(f"Cached top-five contexts are missing for {item['id']}.")
    return units


def page_for_unit(unit: dict) -> int | None:
    location = unit.get("location")
    locations = location if isinstance(location, list) else [location]
    for item in locations:
        if not isinstance(item, dict):
            continue
        page = item.get("page")
        if page is None and item.get("type") == "page":
            page = item.get("number")
        if isinstance(page, int):
            return page
    return None


def image_path_for_unit(unit: dict) -> Path:
    raw_path = (unit.get("content") or {}).get("image_path")
    if not raw_path:
        raise ValueError("A retrieved image has no image_path.")
    path = Path(raw_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    try:
        path.relative_to(PROJECT_ROOT)
    except ValueError as error:
        raise ValueError("Retrieved image path escapes the project directory.") from error

    if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"Retrieved image is missing or unsupported: {path.name}")
    mime_type, _ = mimetypes.guess_type(path.name)
    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError(f"Retrieved image has an unsupported MIME type: {path.name}")
    try:
        with Image.open(path) as image:
            image.verify()
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError(f"Retrieved image is unreadable: {path.name}") from error
    return path


def ragas_context(item_id: str, index: int, unit: dict) -> str | None:
    content = unit.get("content") or {}
    content_type = content.get("type")
    if content_type == "text":
        return (content.get("text") or "").strip() or None
    if content_type == "table":
        return str(content["data"]) if content.get("data") is not None else None
    if content_type != "image":
        return None

    source = image_path_for_unit(unit)
    image_id = hashlib.sha256(
        str(source.relative_to(PROJECT_ROOT)).encode("utf-8")
    ).hexdigest()[:12]
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", item_id)
    target = IMAGE_DIR / f"{safe_id}_{index}_{image_id}{source.suffix.lower()}"
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    target = target.resolve()
    try:
        target.relative_to(IMAGE_DIR.resolve())
    except ValueError as error:
        raise ValueError("Ragas image path escapes the evaluation image directory.") from error
    return str(target)


def validate(dataset: list[dict], retrieval_cache: dict) -> dict:
    ids = {item.get("id") for item in dataset}
    if len(dataset) != 60 or len(ids) != 60 or any(
        item_id not in ids for item_id in PILOT_IDS
    ):
        raise ValueError("Expected 60 unique golden dataset records and all pilot IDs.")

    context_count = 0
    image_count = 0
    for item in dataset:
        if not item.get("user_input") or not item.get("reference"):
            raise ValueError(f"Question or reference is missing for {item['id']}.")
        usable = 0
        for unit in units_for(item, retrieval_cache):
            content = unit.get("content") or {}
            if content.get("type") == "text":
                usable += bool((content.get("text") or "").strip())
            elif content.get("type") == "table":
                usable += content.get("data") is not None
            elif content.get("type") == "image":
                image_path_for_unit(unit)
                usable += 1
                image_count += 1
        if not usable:
            raise ValueError(f"No usable top-five contexts for {item['id']}.")
        context_count += usable

    pilot_types = {
        (unit.get("content") or {}).get("type")
        for unit in units_for(
            next(item for item in dataset if item["id"] == PILOT_IDS[0]),
            retrieval_cache,
        )
    }
    if not {"text", "image"} <= pilot_types:
        raise ValueError(f"{PILOT_IDS[0]} must have text and image evidence.")
    return {"records": len(dataset), "contexts": context_count, "images": image_count}


def load_cache() -> dict:
    if not GENERATION_CACHE_PATH.is_file():
        return {}
    cache = json.loads(GENERATION_CACHE_PATH.read_text(encoding="utf-8"))
    cache = {
        item_id: record
        for item_id, record in cache.items()
        if (
            record.get("response")
            or record.get("scores")
            or record.get("status") in {"failed", "generating", "scoring"}
        )
    }
    for record in cache.values():
        if record.get("scores") and record.get("judge_provider") != JUDGE_PROVIDER:
            record["scores"] = {}
            if record.get("status") == "complete":
                record["status"] = "generated" if record.get("response") else "not run"
    return cache


def save_cache(cache: dict) -> None:
    temporary = GENERATION_CACHE_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(cache, ensure_ascii=True), encoding="utf-8")
    temporary.replace(GENERATION_CACHE_PATH)


def update_workbook(
    dataset: list[dict],
    retrieval_cache: dict,
    generation_cache: dict,
) -> None:
    if GENERATION_WORKBOOK_PATH.is_file():
        workbook = load_workbook(GENERATION_WORKBOOK_PATH)
        sheet = workbook.worksheets[0]
    else:
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Generation Results"
    sheet.delete_rows(1, sheet.max_row)

    completed = [
        record
        for record in generation_cache.values()
        if record.get("status") == "complete"
    ]
    failed = sum(
        record.get("status") == "failed" for record in generation_cache.values()
    )
    rows = [
        ["Generation evaluation"],
        ["Dataset cases", len(dataset)],
        ["Completed", len(completed)],
        ["Failed", failed],
        ["Pending", max(len(dataset) - len(completed) - failed, 0)],
    ]
    for metric in ("faithfulness", "relevance"):
        values = [
            record["scores"][metric]["value"]
            for record in completed
            if metric in record.get("scores", {})
        ]
        rows.append(
            [
                f"{metric.title()} mean (binary pass fraction)",
                round(statistics.mean(values), 3) if values else None,
            ]
        )
    rows.extend(
        [
            ["Ragas version", RAGAS_VERSION],
            ["Generator model", GEMINI_MODEL],
            ["Judge provider", JUDGE_PROVIDER],
            ["Judge deployment", os.getenv("AZURE_OPENAI_DEPLOYMENT", "")],
            [],
            list(HEADERS),
        ]
    )
    section_row = 1
    for offset, values in enumerate(rows):
        for column, value in enumerate(values, start=1):
            sheet.cell(section_row + offset, column, value)
    header_row = section_row + len(rows) - 1
    for cell in sheet[header_row]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")

    for item in dataset:
        record = generation_cache.get(item["id"], {})
        units = units_for(item, retrieval_cache)
        pages = [page_for_unit(unit) for unit in units]
        context_types = sorted(
            {
                (unit.get("content") or {}).get("type")
                for unit in units
                if (unit.get("content") or {}).get("type")
            }
        )
        scores = record.get("scores", {})
        values = (
            [
                item["id"],
                item["modality"],
                item["needs_visual"],
                item["user_input"],
                record.get("response"),
                item["reference"],
                ", ".join(str(page) for page in pages if page is not None),
                ", ".join(context_types),
                record.get("generator_model"),
                record.get("source_count"),
                scores.get("faithfulness", {}).get("value"),
                scores.get("faithfulness", {}).get("reason"),
                scores.get("relevance", {}).get("value"),
                scores.get("relevance", {}).get("reason"),
                record.get("status")
                or ("generated" if record.get("response") else "not run"),
                record.get("error"),
                record.get("evaluated_at"),
            ]
        )
        row_number = sheet.max_row + 1
        for column, value in enumerate(values, start=1):
            sheet.cell(row_number, column, value)
    sheet.freeze_panes = f"A{header_row + 1}"
    sheet.auto_filter.ref = f"A{header_row}:Q{sheet.max_row}"
    for column, width in {"A": 14, "D": 48, "E": 48, "F": 48, "L": 36, "N": 36}.items():
        sheet.column_dimensions[column].width = width
    workbook.save(GENERATION_WORKBOOK_PATH)
    workbook.close()


def azure_client() -> tuple[str, AsyncOpenAI]:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
    api_key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
    deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "").strip()
    if not endpoint or not api_key or not deployment:
        raise ValueError("Azure endpoint, key, and deployment must be set in the local .env.")

    parsed = urlsplit(endpoint)
    path = parsed.path.rstrip("/")
    if path.endswith("/openai/v1/responses"):
        path = path[: -len("/responses")]
    host = parsed.hostname or ""
    if (
        parsed.scheme != "https"
        or parsed.query
        or parsed.fragment
        or not path.endswith("/openai/v1")
        or not (
            host.endswith(".services.ai.azure.com")
            or host.endswith(".openai.azure.com")
        )
    ):
        raise ValueError("The configured Azure endpoint must use the OpenAI v1 route.")
    base_url = urlunsplit((parsed.scheme, parsed.netloc, path + "/", "", ""))
    return deployment, AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=90,
        max_retries=0,
    )


async def evaluate(
    selected: list[dict],
    dataset: list[dict],
    retrieval_cache: dict,
    generation_cache: dict,
) -> None:
    deployment, client = azure_client()
    llm = llm_factory(
        deployment,
        provider="openai",
        client=client,
        adapter="instructor",
    )
    faithfulness = MultiModalFaithfulness(llm=llm)
    relevance = MultiModalRelevance(llm=llm)
    image_policy.ALLOW_LOCAL_FILE_ACCESS = True
    image_policy.ALLOWED_IMAGE_BASE_DIR = str(IMAGE_DIR.resolve())

    try:
        for item in selected:
            item_id = item["id"]
            units = units_for(item, retrieval_cache)
            contexts = [
                context
                for index, unit in enumerate(units)
                if (context := ragas_context(item_id, index, unit)) is not None
            ]
            if not contexts:
                raise ValueError(f"No usable top-five contexts for {item_id}.")

            record = generation_cache.setdefault(item_id, {})
            record.update(
                {
                    "id": item_id,
                    "modality": item["modality"],
                    "needs_visual": item["needs_visual"],
                    "user_input": item["user_input"],
                    "reference": item["reference"],
                    "retrieved_pages": [page_for_unit(unit) for unit in units],
                    "scores": record.get("scores") or {},
                    "judge_provider": JUDGE_PROVIDER,
                    "judge_deployment": deployment,
                    "status": "generating" if not record.get("response") else "scoring",
                    "error": None,
                }
            )

            if not record.get("response"):
                save_cache(generation_cache)
                try:
                    generated = generate_answer(item["user_input"], units)
                except GeminiAPIError as error:
                    record["status"] = "failed"
                    record["error"] = (
                        f"Generator API request failed ({type(error).__name__})."
                    )
                    save_cache(generation_cache)
                    update_workbook(dataset, retrieval_cache, generation_cache)
                    raise
                if not generated.get("answer"):
                    record["status"] = "failed"
                    record["error"] = "Generator returned no answer."
                    save_cache(generation_cache)
                    update_workbook(dataset, retrieval_cache, generation_cache)
                    raise RuntimeError(f"Generator returned no answer for {item_id}.")
                record["response"] = generated["answer"]
                record["generator_model"] = generated.get("model", GEMINI_MODEL)
                record["source_count"] = len(generated.get("sources", []))
                save_cache(generation_cache)

            metrics = {
                "faithfulness": lambda: faithfulness.ascore(
                    response=record["response"],
                    retrieved_contexts=contexts,
                ),
                "relevance": lambda: relevance.ascore(
                    user_input=item["user_input"],
                    response=record["response"],
                    retrieved_contexts=contexts,
                ),
            }
            for name, score in metrics.items():
                if name in record["scores"]:
                    continue
                try:
                    result = await score()
                except APIError as error:
                    record["status"] = "failed"
                    record["error"] = (
                        f"Azure judge API request failed ({type(error).__name__})."
                    )
                    save_cache(generation_cache)
                    update_workbook(dataset, retrieval_cache, generation_cache)
                    raise
                reason = getattr(result, "reason", None)
                record["scores"][name] = {
                    "value": float(result.value),
                    "reason": str(reason) if reason is not None else None,
                }
                save_cache(generation_cache)
                update_workbook(dataset, retrieval_cache, generation_cache)

            record["status"] = "complete"
            record["evaluated_at"] = datetime.now(timezone.utc).isoformat()
            save_cache(generation_cache)
            update_workbook(dataset, retrieval_cache, generation_cache)
            print(
                f"{item_id}: faithfulness={record['scores']['faithfulness']['value']}, "
                f"relevance={record['scores']['relevance']['value']}"
            )
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, choices=(1, 3))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.all != args.confirm or (args.all and args.limit is not None):
        parser.error("--all requires --confirm and cannot be combined with --limit.")
    if args.dry_run and (args.all or args.limit is not None):
        parser.error("--dry-run cannot be combined with a live run.")
    if not args.dry_run and not args.all and args.limit is None:
        args.dry_run = True

    dataset = [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    retrieval_cache = json.loads(RETRIEVAL_CACHE_PATH.read_text(encoding="utf-8"))
    validation = validate(dataset, retrieval_cache)
    print(
        f"Validated {validation['records']} questions, "
        f"{validation['contexts']} cached contexts, {validation['images']} images."
    )
    if args.dry_run:
        print("Dry run; no API calls made.")
        return

    if not GENERATION_CACHE_PATH.is_file():
        if GENERATION_WORKBOOK_PATH.is_file():
            workbook = load_workbook(GENERATION_WORKBOOK_PATH, read_only=True)
            sheet = workbook.worksheets[0]
            has_results = any(
                cell.value == "Generation evaluation"
                for row in sheet.iter_rows(min_col=1, max_col=1)
                for cell in row
            )
            workbook.close()
            if has_results:
                print(
                    "Generation results already exist but the cache is missing; "
                    "inspect the workbook before rerunning."
                )
                return
        generation_cache = {}
    else:
        generation_cache = load_cache()
    by_id = {item["id"]: item for item in dataset}
    if args.all:
        if generation_cache.get(PILOT_IDS[0], {}).get("status") != "complete":
            raise ValueError("Complete the one-case sanity check before --all.")
        selected = dataset
    else:
        if args.limit == 3 and generation_cache.get(PILOT_IDS[0], {}).get("status") != "complete":
            raise ValueError(f"Complete the one-case pilot ({PILOT_IDS[0]}) first.")
        selected = [by_id[item_id] for item_id in PILOT_IDS[: args.limit]]

    update_workbook(dataset, retrieval_cache, generation_cache)
    asyncio.run(evaluate(selected, dataset, retrieval_cache, generation_cache))
    if args.all and all(
        generation_cache.get(item["id"], {}).get("status") in {"complete", "failed"}
        for item in dataset
    ):
        GENERATION_CACHE_PATH.unlink(missing_ok=True)
        print("All 60 cases are recorded; generation cache removed.")
    print(f"Updated {GENERATION_WORKBOOK_PATH}")


if __name__ == "__main__":
    main()
