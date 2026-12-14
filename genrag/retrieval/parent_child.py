"""Small-to-big parent-child expansion and neighbor window stitching."""

from __future__ import annotations

from typing import Dict, List

from genrag.core.models import RetrievedChunk
from genrag.storage.vector_store import VectorStore


class ParentChildExpander:
    """
    Resolves retrieved child chunks to their parent passages and adjacent neighbor windows,
    enhancing LLM comprehension while preserving exact child source/page anchors.
    """

    def __init__(self, vector_store: VectorStore, neighbor_window: int = 1):
        self.vector_store = vector_store
        self.neighbor_window = max(neighbor_window, 0)

    def expand(self, candidates: List[RetrievedChunk]) -> List[RetrievedChunk]:
        if not candidates:
            return []

        parent_ids = [c.chunk.parent_id for c in candidates if c.chunk.parent_id]
        parent_map = self.vector_store.get_chunks_by_ids(list(set(parent_ids)))

        expanded: List[RetrievedChunk] = []
        seen_parent_ids: Dict[str, int] = {}

        for item in candidates:
            parent_text = item.parent_text
            pid = item.chunk.parent_id
            if pid and pid in parent_map:
                parent_text = parent_map[pid].text
                seen_parent_ids[pid] = seen_parent_ids.get(pid, 0) + 1
            elif self.neighbor_window > 0:
                neighbors = self.vector_store.get_neighbor_chunks(
                    item.chunk, window=self.neighbor_window
                )
                if len(neighbors) > 1:
                    parent_text = "\n".join(n.text for n in neighbors)

            expanded.append(item.model_copy(update={"parent_text": parent_text}))

        return expanded
