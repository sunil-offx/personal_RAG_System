"""Golden Q&A benchmark dataset loader, generator, and persistence."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from genrag.core.logging import UsageTracker, get_logger
from genrag.core.models import ChunkLevel
from genrag.providers.llm import LLMProvider
from genrag.storage.vector_store import VectorStore

logger = get_logger(__name__)

GOLDEN_SETS_CACHE = "golden_testsets_local.json"


class GoldenQAItem(BaseModel):
    question: str
    ground_truth: str
    expected_source: Optional[str] = None
    expected_keywords: List[str] = Field(default_factory=list)


def load_dataset_file(path: Path) -> List[GoldenQAItem]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("testset") or data.get("items") or []
    return [GoldenQAItem.model_validate(item) for item in data]


def save_golden_dataset(room_code: str, items: List[GoldenQAItem], cache_file: str = GOLDEN_SETS_CACHE) -> None:
    payload = [item.model_dump() for item in items]
    try:
        sets: Dict[str, list] = {}
        if os.path.exists(cache_file):
            with open(cache_file, "r", encoding="utf-8") as f:
                sets = json.load(f)
        sets[room_code] = payload
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(sets, f, indent=2)
    except Exception as exc:
        logger.warning(f"Failed saving local golden dataset cache: {exc}")


async def get_or_create_golden_dataset(
    *,
    room_code: str,
    vector_store: VectorStore,
    llm: Optional[LLMProvider] = None,
    count: int = 5,
    cache_file: str = GOLDEN_SETS_CACHE,
    tracker: Optional[UsageTracker] = None,
) -> List[GoldenQAItem]:
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                sets = json.load(f)
            if room_code in sets and sets[room_code]:
                return [GoldenQAItem.model_validate(x) for x in sets[room_code]]
        except Exception:
            pass

    chunks = vector_store.get_room_chunks(room_code, levels=[ChunkLevel.CHILD])
    if not chunks:
        chunks = vector_store.get_room_chunks(room_code)
    if not chunks:
        raise ValueError(f"Cannot build golden dataset for room '{room_code}': no chunks indexed.")

    if llm is None:
        raise ValueError(
            f"No cached golden dataset for room '{room_code}' and no LLM configured to synthesize ground-truth pairs."
        )

    step = max(len(chunks) // min(count, len(chunks)), 1)
    sampled = chunks[::step][:count]
    excerpts = "\n\n".join(
        f"[{i+1}] Source={c.source}, Page={c.page}:\n{c.text[:500]}"
        for i, c in enumerate(sampled)
    )
    prompt = f"""Based ONLY on these study excerpts, generate exactly {len(sampled)} factual Q&A benchmark items.
Each ground_truth must be strictly supported by the cited excerpt.

Excerpts:
{excerpts}

Respond ONLY with JSON:
{{
  "testset": [
    {{
      "question": "Specific study question?",
      "ground_truth": "Concise ground truth answer directly from the excerpt.",
      "expected_source": "filename.pdf",
      "expected_keywords": ["term1", "term2"]
    }}
  ]
}}"""

    data = await llm.agenerate_json(
        [{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=900,
        tracker=tracker,
        stage="dataset_synthesis",
    )
    raw_items = data if isinstance(data, list) else (data.get("testset") or data.get("qa_pairs") or [])
    items = [GoldenQAItem.model_validate(x) for x in raw_items if isinstance(x, dict)]
    if not items:
        raise ValueError("LLM failed to generate valid golden Q&A items.")

    save_golden_dataset(room_code, items, cache_file=cache_file)
    return items
