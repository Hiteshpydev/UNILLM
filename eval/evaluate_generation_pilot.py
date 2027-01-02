"""Generate answers for the golden dataset and score them with Ragas."""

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
import tempfile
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
GENERATION_WORKBOOK_PATH = EVAL_DIR / "result_generation.xlsx"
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

sys.path.insert(0, str(PROJECT_ROOT / "app"))
from embeddings import embedder
from app.retrieval.retriever import retrieve_chunks


def load_dataset() -> list[dict]:
    dataset = [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ids = {item.get("id") for item in dataset}
    if len(dataset) != 60 or len(ids) != 60:
        raise ValueError("Expected 60 unique golden dataset records.")
    for item in dataset:
        if not item.get("user_input") or not item.get("reference"):
            raise ValueError(f"Question or reference is missing for {item['id']}.")
    return dataset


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


def ragas_context(
    item_id: str,
    index: int,
    unit: dict,
    image_dir: Path,
) -> str | None:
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
    target = image_dir / f"{safe_id}_{index}_{image_id}{source.suffix.lower()}"
    image_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return str(target.resolve())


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


def load_existing_results() -> dict[str, dict]:
    if not GENERATION_WORKBOOK_PATH.is_file():
        return {}
    workbook = load_workbook(GENERATION_WORKBOOK_PATH, read_only=True, data_only=True)
    try:
        sheet = workbook.worksheets[0]
        header_row = next(
            (
                row_number
                for row_number, row in enumerate(
                    sheet.iter_rows(min_col=1, max_col=1, values_only=True),
                    start=1,
                )
                if row[0] == "ID"
            ),
            None,
        )
        if header_row is None:
            return {}
        results = {}
        for values in sheet.iter_rows(min_row=header_row + 1, values_only=True):
            if not values or not isinstance(values[0], str) or not values[0].startswith("ML-"):
                continue
            scores = {}
            for name, value_index, reason_index in (
                ("faithfulness", 10, 11),
                ("relevance", 12, 13),
            ):
                if values[value_index] is not None:
                    scores[name] = {
                        "value": float(values[value_index]),
                        "reason": values[reason_index],
                    }
            results[values[0]] = {
                "id": values[0],
                "response": values[4],
                "retrieved_pages": [
                    int(page.strip())
                    for page in str(values[6] or "").split(",")
                    if page.strip().isdigit()
                ],
                "context_types": [
                    value.strip()
                    for value in str(values[7] or "").split(",")
                    if value.strip()
                ],
                "generator_model": values[8],
                "source_count": values[9],
                "scores": scores,
                "status": values[14],
                "error": values[15],
                "evaluated_at": values[16],
            }
        return results
    finally:
        workbook.close()


def write_workbook(dataset: list[dict], results: dict[str, dict]) -> None:
    if GENERATION_WORKBOOK_PATH.is_file():
        workbook = load_workbook(GENERATION_WORKBOOK_PATH)
        sheet = workbook.worksheets[0]
    else:
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Generation Results"
    sheet.delete_rows(1, sheet.max_row)

    completed = [
        record for record in results.values() if record.get("status") == "complete"
    ]
    failed = sum(record.get("status") == "failed" for record in results.values())
    summary = [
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
        summary.append(
            [
                f"{metric.title()} mean (binary pass fraction)",
                round(statistics.mean(values), 3) if values else None,
            ]
        )
    summary.extend(
        [
            ["Ragas version", RAGAS_VERSION],
            ["Generator model", GEMINI_MODEL],
            ["Judge provider", JUDGE_PROVIDER],
            ["Judge deployment", os.getenv("AZURE_OPENAI_DEPLOYMENT", "")],
            [],
            list(HEADERS),
        ]
    )
    for row_number, values in enumerate(summary, start=1):
        for column, value in enumerate(values, start=1):
            sheet.cell(row_number, column, value)
    header_row = len(summary)
    for cell in sheet[header_row]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")

    for item in dataset:
        record = results.get(item["id"], {})
        scores = record.get("scores", {})
        values = (
            item["id"],
            item["modality"],
            item["needs_visual"],
            item["user_input"],
            record.get("response"),
            item["reference"],
            ", ".join(str(page) for page in record.get("retrieved_pages", [])),
            ", ".join(record.get("context_types", [])),
            record.get("generator_model"),
            record.get("source_count"),
            scores.get("faithfulness", {}).get("value"),
            scores.get("faithfulness", {}).get("reason"),
            scores.get("relevance", {}).get("value"),
            scores.get("relevance", {}).get("reason"),
            record.get("status", "not run"),
            record.get("error"),
            record.get("evaluated_at"),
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


async def evaluate(
    dataset: list[dict],
    results: dict[str, dict],
    image_dir: Path,
) -> None:
    deployment, client = azure_client()
    llm = llm_factory(deployment, provider="openai", client=client, adapter="instructor")
    faithfulness = MultiModalFaithfulness(llm=llm)
    relevance = MultiModalRelevance(llm=llm)
    image_policy.ALLOW_LOCAL_FILE_ACCESS = True
    image_policy.ALLOWED_IMAGE_BASE_DIR = str(image_dir.resolve())

    try:
        for item in dataset:
            item_id = item["id"]
            record = results.setdefault(item_id, {})
            if (
                record.get("status") == "complete"
                and record.get("generator_model") == GEMINI_MODEL
                and {"faithfulness", "relevance"} <= record.get("scores", {}).keys()
            ):
                continue
            if record.get("generator_model") != GEMINI_MODEL:
                record.clear()

            try:
                units = retrieve_chunks(
                    question=item["user_input"],
                    session_id=EVAL_SESSION_ID,
                    limit=10,
                    dense_limit=30,
                    sparse_limit=30,
                    candidate_limit=20,
                    rerank=True,
                )[:5]
                if not units:
                    raise ValueError(f"No retrieved contexts for {item_id}.")
                contexts = [
                    context
                    for index, unit in enumerate(units)
                    if (
                        context := ragas_context(item_id, index, unit, image_dir)
                    ) is not None
                ]
                if not contexts:
                    raise ValueError(f"No usable retrieved contexts for {item_id}.")

                record.update(
                    {
                        "id": item_id,
                        "retrieved_pages": [
                            page_for_unit(unit)
                            for unit in units
                            if page_for_unit(unit) is not None
                        ],
                        "context_types": sorted(
                            {
                                (unit.get("content") or {}).get("type")
                                for unit in units
                                if (unit.get("content") or {}).get("type")
                            }
                        ),
                        "scores": record.get("scores", {}),
                        "status": "generating" if not record.get("response") else "scoring",
                        "error": None,
                    }
                )
                write_workbook(dataset, results)

                if not record.get("response"):
                    generated = generate_answer(item["user_input"], units)
                    if not generated.get("answer"):
                        raise ValueError(f"Generator returned no answer for {item_id}.")
                    record["response"] = generated["answer"]
                    record["generator_model"] = generated.get("model", GEMINI_MODEL)
                    record["source_count"] = len(generated.get("sources", []))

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
                    result = await score()
                    reason = getattr(result, "reason", None)
                    record["scores"][name] = {
                        "value": float(result.value),
                        "reason": str(reason) if reason is not None else None,
                    }

                record["status"] = "complete"
                record["evaluated_at"] = datetime.now(timezone.utc).isoformat()
                write_workbook(dataset, results)
                print(
                    f"{item_id}: faithfulness={record['scores']['faithfulness']['value']}, "
                    f"relevance={record['scores']['relevance']['value']}"
                )
            except GeminiAPIError:
                record["status"] = "failed"
                record["error"] = "Generator API request failed."
                write_workbook(dataset, results)
                raise
            except APIError:
                record["status"] = "failed"
                record["error"] = "Judge API request failed."
                write_workbook(dataset, results)
                raise
            except ValueError as error:
                record["status"] = "failed"
                record["error"] = str(error)
                write_workbook(dataset, results)
                raise
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run live retrieval, generation, and scoring.")
    args = parser.parse_args()
    dataset = load_dataset()
    results = load_existing_results()
    if not args.run:
        print(f"Validated {len(dataset)} golden questions. No API calls made.")
        return

    with tempfile.TemporaryDirectory(prefix="unilm-eval-") as temp_dir:
        temp_path = Path(temp_dir)
        embedder.EMBEDDING_CACHE_PATH = temp_path / "embeddings.sqlite3"
        asyncio.run(evaluate(dataset, results, temp_path / "images"))
    print(f"Updated {GENERATION_WORKBOOK_PATH}")


if __name__ == "__main__":
    main()
