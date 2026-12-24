"""The on-disk index: one file holding every chunk, its label and its vector."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from auditbrain.core.exceptions import IndexStoreError
from auditbrain.domain.models import Asker, Chunk

NO_EMBEDDINGS = "none"


class ChunkIndex:
    """Chunks and vectors in memory, saved together so they can't drift apart."""

    def __init__(self, embedding_model: str) -> None:
        """Create an empty index for vectors from one embedding model."""
        self.embedding_model = embedding_model
        self.chunks: list[Chunk] = []
        self.vectors: NDArray[np.float32] = np.zeros((0, 0), dtype=np.float32)
        # Document id -> hash of everything its chunks were built from.
        self.fingerprints: dict[str, str] = {}

    def replace_document(
        self, doc_id: str, fingerprint: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> None:
        """Swap in a document's new chunks. Nothing on disk changes until :meth:`save`."""
        self.remove_document(doc_id)
        new = np.array(vectors, dtype=np.float32).reshape(len(chunks), -1)
        self.vectors = np.vstack([self.vectors, new]) if self.chunks else new
        self.chunks += chunks
        self.fingerprints[doc_id] = fingerprint

    def remove_document(self, doc_id: str) -> None:
        """Forget a document."""
        keep = [i for i, c in enumerate(self.chunks) if c.label.id != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep]
        self.fingerprints.pop(doc_id, None)

    def visible_to(self, asker: Asker) -> list[int]:
        """Positions of the chunks this person may search. Every search starts here."""
        return [i for i, c in enumerate(self.chunks) if asker.may_see(c.label)]

    def save(self, path: Path) -> None:
        """Write the index, replacing the old file in one step so readers never see half."""
        meta = {
            "embedding_model": self.embedding_model,
            "fingerprints": self.fingerprints,
            "chunks": [c.model_dump(mode="json") for c in self.chunks],
        }
        temporary = path.with_name(path.name + ".tmp")
        try:
            with temporary.open("wb") as f:
                np.savez_compressed(f, vectors=self.vectors, meta=np.array(json.dumps(meta)))
            os.replace(temporary, path)
        except OSError as e:
            raise IndexStoreError(f"Could not save the index to {path}: {e}") from e

    @classmethod
    def load(cls, path: Path) -> ChunkIndex:
        """Load an index written by :meth:`save`."""
        if not path.exists():
            raise IndexStoreError(f"No index at {path}. Run `auditbrain sync` first.")
        try:
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
                index = cls(meta["embedding_model"])
                index.vectors = data["vectors"]
            index.fingerprints = meta["fingerprints"]
            index.chunks = [Chunk.model_validate(c) for c in meta["chunks"]]
        except Exception as e:  # zip, JSON, numpy and pydantic errors all mean the same thing
            raise IndexStoreError(
                f"The index at {path} is damaged or from another version ({e}). "
                "Delete it and run `auditbrain sync`."
            ) from e
        return index
