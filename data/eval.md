# Evaluating the Multimodal RAG — ML (R17A0534) Golden Set

Evaluates a multimodal RAG over `MACHINE_LEARNING_R17A0534_.pdf` (120 pages, 189 embedded images: figures, equations and some tables) with:

1. **Retrieval:** Recall@5 and Recall@10 (page level)
2. **Generation:** Ragas **MultiModalFaithfulness** and **MultiModalRelevance**

## 1. Files

| File | Purpose |
|---|---|
| `golden_dataset_ml_60qa.jsonl` | Main dataset (lists kept as real lists) |
| `golden_dataset_ml_60qa.csv` | Same data, flat (lists joined with `;`, contexts with ` \|\| `). Opens in Excel/Sheets |
| `eval.md` | This file |

### Schema

| Field | Meaning |
|---|---|
| `id` | `ML-001` … `ML-060` |
| `user_input` | The question (Ragas column name) |
| `reference` | Golden answer (Ragas column name) |
| `reference_contexts` | Short evidence snippets (Ragas column name). Figure items start with `[FIGURE]` and describe what the figure shows |
| `gold_pages` | **1-based PDF page index** of the evidence. This is the retrieval ground truth |
| `printed_pages` | Page number printed on the page (`PDF page − 5`) for reference only |
| `modality` | `text` (24), `table` (12), `figure` (16), `multi_hop` (8) |
| `evidence_modalities` | Which kinds of evidence are needed, e.g. `["table","figure"]` |
| `needs_visual` | `true` (27 items) if the answer lives in a raster image (figure, equation image, table image), so text-only parsing will likely miss it |
| `question_type`, `difficulty`, `unit`, `topic` | Slicing columns (difficulty: 17 easy / 36 medium / 7 hard) |

Composition: 12 of 60 questions need more than one gold page; 49 distinct pages are covered; Units I–V are all represented (Unit II is heaviest because it holds most of the figures and tables).

## 2. Conventions (decide these once, keep them fixed)

- **Unit of retrieval:** each retrieved item (text chunk, table crop, figure crop, or whole page image) must carry the **PDF page** it came from. Page is the matching key, so your chunking strategy doesn't have to match mine.
- **k counts retrieved items, not pages.** If 3 of your top-5 chunks come from the same page, they cover 1 page. That penalty is intentional: duplicates waste context slots.
- **Recall@k** = (gold pages found in top-k) / (number of gold pages). For the 48 single-page questions this equals Hit@k. For multi-page questions it rewards finding all the evidence.
- **Hit@k** (any gold page in top-k) and **MRR** are reported alongside as secondary metrics.
- Retrieve **once with k = 10** and slice `[:5]`, `[:10]`, so both metrics come from the same ranking.

## 3. Retrieval metrics: Recall@5 and Recall@10

Plug your retriever into `retrieve(question, k)` and run. This code was tested against mock retrievers (perfect, always-wrong, gold-at-rank-7) and produced the expected 1.0 / 0.0 / (0.0 @5, 1.0 @10) results.

Save as `eval_rag.py`:

```python
"""Retrieval + answer-quality evaluation for a multimodal RAG on the ML golden set.

Plug in two functions:
  retrieve(question, k)            -> list of retrieved units, best first
  generate(question, contexts)     -> answer string
Each retrieved unit is a dict:
  {"page": 33,                      # 1-based PDF page the unit comes from (REQUIRED)
   "type": "text" | "image",        # what you will pass to the generator / Ragas
   "content": "chunk text" | "path/to/crop_or_page.png"}
"""
import json, collections, statistics

DATASET = "golden_dataset_ml_60qa.jsonl"
KS = (5, 10)


def load(path=DATASET):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# ---------- retrieval metrics (page level) ----------
def recall_at_k(gold_pages, retrieved_pages, k):
    """Fraction of gold pages found among the pages of the top-k retrieved units."""
    gold = set(gold_pages)
    return len(gold & set(retrieved_pages[:k])) / len(gold)


def hit_at_k(gold_pages, retrieved_pages, k):
    """1.0 if at least one gold page is in the top-k, else 0.0."""
    return float(bool(set(gold_pages) & set(retrieved_pages[:k])))


def first_gold_rank(gold_pages, retrieved_pages):
    for i, p in enumerate(retrieved_pages, 1):
        if p in set(gold_pages):
            return i
    return None


def evaluate_retrieval(dataset, retrieve, ks=KS):
    kmax = max(ks)
    per_item = []
    for item in dataset:
        units = retrieve(item["user_input"], kmax)
        pages = [u["page"] for u in units]
        rec = {"id": item["id"], "modality": item["modality"],
               "difficulty": item["difficulty"], "unit": item["unit"]}
        for k in ks:
            rec[f"recall@{k}"] = recall_at_k(item["gold_pages"], pages, k)
            rec[f"hit@{k}"] = hit_at_k(item["gold_pages"], pages, k)
        r = first_gold_rank(item["gold_pages"], pages)
        rec["rr"] = 1.0 / r if r else 0.0
        per_item.append(rec)
    return per_item


def summarize(per_item, group_by=None, ks=KS):
    groups = collections.defaultdict(list)
    for r in per_item:
        groups[r[group_by] if group_by else "ALL"].append(r)
    table = {}
    for g, rs in sorted(groups.items()):
        row = {"n": len(rs)}
        for k in ks:
            row[f"recall@{k}"] = round(statistics.mean(x[f"recall@{k}"] for x in rs), 3)
            row[f"hit@{k}"] = round(statistics.mean(x[f"hit@{k}"] for x in rs), 3)
        row["mrr"] = round(statistics.mean(x["rr"] for x in rs), 3)
        table[g] = row
    return table


if __name__ == "__main__":
    # Replace with your real retriever / generator
    def retrieve(q, k):
        raise NotImplementedError

    data = load()
    per_item = evaluate_retrieval(data, retrieve)
    for key in (None, "modality", "difficulty", "unit"):
        print(key or "overall", json.dumps(summarize(per_item, key), indent=2))
```

Optional: render pages to images if your pipeline indexes page images or you need image contexts for Ragas:

```bash
pdftoppm -r 150 -png MACHINE_LEARNING_R17A0534_.pdf pages/page   # pages/page-001.png ... page-120.png
```

## 4. Generation metrics: Ragas multimodal

Both metrics are **LLM-judged, reference-free, and binary per sample** (0 or 1), so the mean is the fraction of answers judged faithful/relevant:

- **MultiModalFaithfulness**: is every claim in the response supported by the retrieved visual and/or text contexts?
- **MultiModalRelevance**: does the response align with the question and the retrieved contexts?

Requirements (from the Ragas docs): a **vision-capable judge LLM**; `retrieved_contexts` may mix text strings with image **local paths, URLs, or base64 data URIs** (jpg, png, gif, webp, bmp). Feed it **what your generator actually saw**: the top-5 contexts here.

```python
import asyncio, statistics, collections, json
from openai import AsyncOpenAI
from ragas.llms.base import llm_factory
from ragas.metrics.collections import MultiModalFaithfulness, MultiModalRelevance
from eval_rag import load

TOP_K_FOR_GENERATION = 5
sem = asyncio.Semaphore(5)  # be polite to the API

async def score_one(item, retrieve, generate, faith, rel):
    units = retrieve(item["user_input"], TOP_K_FOR_GENERATION)
    contexts = [u["content"] for u in units]            # text strings and/or image paths
    response = generate(item["user_input"], units)      # your RAG's answer
    async with sem:
        f = await faith.ascore(response=response, retrieved_contexts=contexts)
        r = await rel.ascore(user_input=item["user_input"], response=response,
                             retrieved_contexts=contexts)
    return {"id": item["id"], "modality": item["modality"], "response": response,
            "faithfulness": f.value, "relevance": r.value}

async def run(retrieve, generate):
    llm = llm_factory("gpt-4o", client=AsyncOpenAI())   # must be vision-capable
    faith, rel = MultiModalFaithfulness(llm=llm), MultiModalRelevance(llm=llm)
    rows = await asyncio.gather(*[score_one(d, retrieve, generate, faith, rel) for d in load()])
    by = collections.defaultdict(list)
    for r in rows:
        by["ALL"].append(r); by[r["modality"]].append(r)
    for g, rs in by.items():
        print(g, len(rs),
              "faithfulness", round(statistics.mean(x["faithfulness"] for x in rs), 3),
              "relevance", round(statistics.mean(x["relevance"] for x in rs), 3))
    json.dump(rows, open("ragas_results.json", "w"), indent=2)

# asyncio.run(run(retrieve, generate))
```

> **Not executed here.** The Ragas snippet follows the current Ragas docs (Collections API) but needs your API key and a vision-capable model, so I couldn't run it. Ragas has changed its API between releases: if your installed version rejects the import, use the legacy form below, and check `pip show ragas`.

Legacy API (older Ragas, deprecated in current docs):

```python
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import MultiModalFaithfulness, MultiModalRelevance

sample = SingleTurnSample(user_input=q, response=answer, retrieved_contexts=contexts)
await MultiModalFaithfulness().single_turn_ascore(sample)
await MultiModalRelevance().single_turn_ascore(sample)
```

### Add one answer-correctness check

The two Ragas multimodal metrics never look at `reference`, so a fluent, grounded-but-wrong answer can still score 1.0 on both. Add a correctness judge that compares `response` with `reference`. A vision-capable LLM-as-judge works, or Ragas' text-only `FactualCorrectness` (verify the name in your version). Report it next to faithfulness and relevance.

## 5. Recommended run order

1. **Oracle run (sanity check).** Pass the gold pages themselves as contexts (`gold_pages` → page images). This is your upper bound on generation quality. If faithfulness/correctness is low here, the problem is the generator or judge, not retrieval.
2. **Real run.** Your retriever, k = 10 for retrieval metrics, top-5 to the generator.
3. **Slice results** by `modality`, `needs_visual`, `difficulty`, `unit`. The most informative split is **`needs_visual = true` vs `false`**: a large gap means your pipeline is losing information in figures, equation images and table images.

## 6. Results template

| Slice | n | Recall@5 | Recall@10 | Hit@10 | MRR | Faithfulness | Relevance | Correctness |
|---|---|---|---|---|---|---|---|---|
| Overall | 60 | | | | | | | |
| text | 24 | | | | | | | |
| table | 12 | | | | | | | |
| figure | 16 | | | | | | | |
| multi_hop | 8 | | | | | | | |
| needs_visual = true | 27 | | | | | | | |
| needs_visual = false | 33 | | | | | | | |

Reading it: Recall@5 ≪ Recall@10 means the evidence is found but ranked too low (add a reranker). Low Recall@10 on `figure` and `needs_visual` means the figures were never indexed well (add captioning, OCR, or image embeddings). High recall but low faithfulness points at the generator or prompt.

## 7. Known quirks in the source PDF (so you don't blame your RAG)

- **Index page numbers are off for later units.** The index (PDF p.5) lists *Q Learning* at page 82, but that section is actually on printed page 89. The index question (`ML-036`) is graded against what the **index says**; `gold_pages` is the index page itself (PDF page 5).
- **Table 2 (PDF p.68)** shows 0.032 for the product rule on C3, whereas 0.3 × 0.4 × 0.2 = 0.024. No question depends on that cell.
- **KD-tree leaf labels:** the leaf coordinates in Figure 9 don't exactly match the point list in the text, so questions only ask about the root and its children, and the split values.
- A few figure questions (Figure 4 on p.79 and Figure 5 on p.82) rely on the figure **captions** for the exact answer. Treat them as easier if your pipeline indexes captions.
- The PDF has a proper text layer, but equations, several tables and most figures are embedded **images**, so text-only parsing will miss the `needs_visual = true` items.
