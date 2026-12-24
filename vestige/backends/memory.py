"""In-memory vector store backed by numpy.

Implements the same operations as Qdrant (insert, search, filter, retrieve)
using vectorised numpy similarity.  Designed for:
- Unit and integration tests without Docker
- Benchmarks that measure Vestige's indexing overhead in isolation
- Rapid prototyping and demos

Vectors live in one matrix and every filtered payload field gets a flat array,
built on its first use and kept up to date after that.  Every search is exact.
"""

from __future__ import annotations

import copy
import threading
from collections.abc import Iterable
from typing import Any, cast

import numpy as np

_RANGE_OPS = ("gte", "lte", "lt", "gt")
_SCALARS = frozenset({str, int, float, bool, type(None)})
#: Integers beyond this lose precision as float64, so they are compared in Python.
_MAX_EXACT_INT = 2**53
_MIN_ROWS = 64


class _NumberColumn:
    """One payload field as float64; a missing value is NaN and matches no range."""

    def __init__(self, capacity: int) -> None:
        self.data = np.full(capacity, np.nan)
        self.usable = True

    def set(self, row: int, value: Any) -> None:
        if value is None:
            self.data[row] = np.nan
        elif isinstance(value, float) or (
            isinstance(value, (int, np.integer)) and -_MAX_EXACT_INT <= value <= _MAX_EXACT_INT
        ):
            self.data[row] = value
        else:
            self.usable = False


class _MatchColumn:
    """One payload field as integer codes, for equality and set membership."""

    def __init__(self, capacity: int) -> None:
        self.data = np.full(capacity, -1, dtype=np.int64)
        self.codes: dict[Any, int] = {}
        self.usable = True

    def set(self, row: int, value: Any) -> None:
        try:
            self.data[row] = self.codes.setdefault(value, len(self.codes))
        except TypeError:  # unhashable: compared in Python instead
            self.usable = False


class _Collection:
    def __init__(self, name: str, vector_size: int, distance: str) -> None:
        self.name = name
        self.vector_size = vector_size
        self.distance = distance  # "cosine" | "dot" | "euclidean"
        self.payload_indices: set[str] = set()
        self.row_of: dict[str, int] = {}
        self.ids: list[str] = []
        self.payloads: list[dict[str, Any]] = []
        self.vectors = np.empty((_MIN_ROWS, vector_size))
        self.norms = np.empty(_MIN_ROWS)
        self.alive = np.zeros(_MIN_ROWS, dtype=bool)
        self.numbers: dict[str, _NumberColumn] = {}
        self.matches: dict[str, _MatchColumn] = {}

    def __len__(self) -> int:
        return len(self.row_of)

    # -- write ---------------------------------------------------------

    def put(self, point_id: str, vector: np.ndarray, payload: dict[str, Any]) -> None:
        row = self.row_of.get(point_id)
        if row is None:
            row = len(self.ids)
            if row == len(self.alive):
                self._resize(2 * row)
            self.ids.append(point_id)
            self.payloads.append(payload)
            self.row_of[point_id] = row
            self.alive[row] = True
        else:
            self.payloads[row] = payload
        self.vectors[row] = vector
        self.norms[row] = np.linalg.norm(vector) or 1.0
        for columns in (self.numbers, self.matches):
            for name, column in columns.items():
                column.set(row, payload.get(name))

    def patch(self, point_id: str, payload: dict[str, Any]) -> None:
        row = self.row_of.get(point_id)
        if row is None:
            return
        self.payloads[row].update(payload)
        for columns in (self.numbers, self.matches):
            for name in columns.keys() & payload.keys():
                columns[name].set(row, payload[name])

    def remove(self, rows: Iterable[int]) -> int:
        count = 0
        for row in rows:
            del self.row_of[self.ids[row]]
            self.payloads[row] = {}
            self.alive[row] = False
            count += 1
        if len(self.ids) > 2 * len(self.row_of) + _MIN_ROWS:
            self._compact()
        return count

    def _resize(self, capacity: int) -> None:
        def grow(old: np.ndarray, fill: Any) -> np.ndarray:
            new = np.full((capacity, *old.shape[1:]), fill, dtype=old.dtype)
            new[: len(old)] = old
            return new

        self.vectors = grow(self.vectors, 0.0)
        self.norms = grow(self.norms, 1.0)
        self.alive = grow(self.alive, False)
        for number in self.numbers.values():
            number.data = grow(number.data, np.nan)
        for match in self.matches.values():
            match.data = grow(match.data, -1)

    def _compact(self) -> None:
        """Drop deleted rows; insertion order stays."""
        keep = np.flatnonzero(self.alive[: len(self.ids)])
        capacity = max(_MIN_ROWS, 2 * len(keep))
        self.ids = [self.ids[row] for row in keep]
        self.payloads = [self.payloads[row] for row in keep]
        self.row_of = {point_id: row for row, point_id in enumerate(self.ids)}
        vectors, norms = np.empty((capacity, self.vector_size)), np.empty(capacity)
        vectors[: len(keep)], norms[: len(keep)] = self.vectors[keep], self.norms[keep]
        self.vectors, self.norms = vectors, norms
        self.alive = np.arange(capacity) < len(keep)
        self.numbers, self.matches = {}, {}  # rebuilt on the next use

    # -- read ----------------------------------------------------------

    def number(self, name: str) -> _NumberColumn:
        column = self.numbers.get(name)
        if column is None:
            column = self.numbers[name] = _NumberColumn(len(self.alive))
            for row in self.row_of.values():
                column.set(row, self.payloads[row].get(name))
        return column

    def match(self, name: str) -> _MatchColumn:
        column = self.matches.get(name)
        if column is None:
            column = self.matches[name] = _MatchColumn(len(self.alive))
            for row in self.row_of.values():
                column.set(row, self.payloads[row].get(name))
        return column

    def rows(self, filters: dict | None) -> np.ndarray:
        """Rows that match all conditions, in insertion order."""
        n = len(self.ids)
        mask = self.alive[:n].copy()
        slow: dict[str, Any] = {}
        for name, condition in (filters or {}).items():
            hit = self._vectorised(name, condition, n)
            if hit is None:
                slow[name] = condition
            else:
                mask &= hit
        found = np.flatnonzero(mask)
        if slow:
            return np.array([r for r in found if _matches(self.payloads[r], slow)], dtype=np.int64)
        return found

    def _vectorised(self, name: str, condition: Any, n: int) -> np.ndarray | None:
        """Mask for one condition, or None when it needs a comparison in Python."""
        if isinstance(condition, dict) and "any" not in condition:
            bounds = {op: condition[op] for op in _RANGE_OPS if op in condition}
            if not all(isinstance(b, (int, float)) for b in bounds.values()):
                return None
            number = self.number(name)
            if not number.usable:
                return None
            values = number.data[:n]
            mask = np.ones(n, dtype=bool)
            if "gte" in bounds:
                mask &= values >= bounds["gte"]
            if "lte" in bounds:
                mask &= values <= bounds["lte"]
            if "lt" in bounds:
                mask &= values < bounds["lt"]
            if "gt" in bounds:
                mask &= values > bounds["gt"]
            return mask
        match = self.match(name)
        if not match.usable:
            return None
        try:
            if isinstance(condition, dict):
                wanted = [c for v in condition["any"] if (c := match.codes.get(v)) is not None]
                return cast(np.ndarray, np.isin(match.data[:n], wanted))
            return cast(np.ndarray, match.data[:n] == match.codes.get(condition, -2))
        except TypeError:  # unhashable condition
            return None

    def score(self, query: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Similarity of the given rows; always higher-is-better."""
        n = len(self.ids)
        # Copying most of the matrix costs more than scoring all of it.
        whole = 2 * len(rows) > n
        vectors = self.vectors[:n] if whole else self.vectors[rows]
        if self.distance == "euclidean":
            scores = -np.linalg.norm(vectors - query, axis=1)
        else:
            scores = vectors @ query
            if self.distance == "cosine":
                scale = np.linalg.norm(query) or 1.0
                scores = scores / ((self.norms[:n] if whole else self.norms[rows]) * scale)
        return cast(np.ndarray, scores[rows] if whole else scores)

    def as_dict(self, row: int, score: float | None = None) -> dict:
        """A copy of a stored point, so callers cannot change stored state."""
        result: dict[str, Any] = {
            "id": self.ids[row],
            "vector": self.vectors[row].tolist(),
            "payload": _copy_payload(self.payloads[row]),
        }
        if score is not None:
            result["score"] = score
        return result


class MemoryStore:
    """In-memory vector store with the same semantics as Qdrant.

    Safe to use from several threads: one lock guards every operation.
    For async usage, wrap calls in ``asyncio.to_thread``.
    """

    def __init__(self) -> None:
        self._collections: dict[str, _Collection] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Collection lifecycle
    # ------------------------------------------------------------------

    def create_collection(self, name: str, vector_size: int, distance: str = "cosine") -> None:
        with self._lock:
            if name not in self._collections:
                self._collections[name] = _Collection(name, vector_size, distance)

    def collection_exists(self, name: str) -> bool:
        return name in self._collections

    def collection_names(self) -> list[str]:
        """Names of all collections, sorted."""
        return sorted(self._collections)

    def delete_collection(self, name: str) -> None:
        """Remove a collection and all its points."""
        with self._lock:
            self._collections.pop(name, None)

    def create_payload_index(self, collection: str, field_name: str) -> None:
        if collection in self._collections:
            self._collections[collection].payload_indices.add(field_name)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def upsert(self, collection: str, points: list[dict]) -> None:
        """Insert or update points.

        Each dict must have ``id``, ``vector``, and ``payload`` keys.
        Vectors and payloads are copied on write so later caller-side
        mutation cannot corrupt stored points.

        Raises:
            ValueError: If any vector does not match the collection's
                configured ``vector_size``.
        """
        with self._lock:
            col = self._collections[collection]
            for p in points:
                if len(p["vector"]) != col.vector_size:
                    raise ValueError(
                        f"vector for point {p['id']!r} has dimension {len(p['vector'])}, "
                        f"expected {col.vector_size} for collection {collection!r}"
                    )
                vector = np.asarray(p["vector"], dtype=np.float64)
                col.put(p["id"], vector, _copy_payload(p["payload"]))

    def set_payload(self, collection: str, point_id: str, payload: dict) -> None:
        with self._lock:
            self._collections[collection].patch(point_id, _copy_payload(payload))

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_points(self, collection: str, ids: list[str]) -> int:
        """Delete points by id.  Returns the number actually removed."""
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return 0
            return col.remove(col.row_of[pid] for pid in dict.fromkeys(ids) if pid in col.row_of)

    def delete_points_in_time_range(
        self,
        collection: str,
        start_ms: int,
        end_ms_exclusive: int,
        *,
        field: str = "timestamp_ms",
    ) -> int:
        """Delete points with ``start_ms <= payload[field] < end_ms_exclusive``.

        Points missing *field* are never deleted.  Returns the number of
        points removed (0 for a missing collection).
        """
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return 0
            return col.remove(col.rows({field: {"gte": start_ms, "lt": end_ms_exclusive}}).tolist())

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def retrieve(self, collection: str, ids: list[str]) -> list[dict]:
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return []
            return [col.as_dict(col.row_of[pid]) for pid in ids if pid in col.row_of]

    def search(
        self,
        collection: str,
        query_vector: list[float],
        limit: int = 10,
        payload_filter: dict | None = None,
    ) -> list[dict]:
        """Exact nearest-neighbour search with optional payload filtering.

        Args:
            collection: Collection name.
            query_vector: Query embedding.
            limit: Max results.
            payload_filter: Dict of ``{field: value}`` for exact match,
                or ``{field: {"gte": v, "lte": v}}`` for range,
                or ``{field: {"any": [...]}}`` for set membership.

        Returns:
            List of ``{"id", "vector", "payload", "score"}`` dicts,
            sorted by score descending.  Scores are always
            higher-is-better: euclidean distances are negated.
        """
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return []
            rows = col.rows(payload_filter)
            top_k = min(limit, len(rows))
            if top_k <= 0:
                return []
            scores = col.score(np.asarray(query_vector, dtype=np.float64), rows)
            top = np.argpartition(scores, -top_k)[-top_k:]
            top = top[np.argsort(scores[top])[::-1]]
            return [col.as_dict(rows[i], score=float(scores[i])) for i in top]

    def scroll(
        self,
        collection: str,
        payload_filter: dict | None = None,
        limit: int = 10,
        order_by: str | None = None,
    ) -> list[dict]:
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return []
            rows = col.rows(payload_filter)
            if order_by is not None:
                order = col.number(order_by)
                if order.usable:
                    keys = np.nan_to_num(order.data[rows], nan=0.0)
                    rows = rows[np.argsort(keys, kind="stable")]
                else:
                    rows = np.array(
                        sorted(rows, key=lambda r: col.payloads[r].get(order_by, 0)),
                        dtype=np.int64,
                    )
            return [col.as_dict(row) for row in rows[:limit]]

    def latest_id(self, collection: str, payload_filter: dict, field: str) -> str | None:
        """Id of the matching point with the highest *field*, without copying any point."""
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return None
            rows = col.rows(payload_filter)
            column = col.number(field)
            if not column.usable:
                known = [r for r in rows if col.payloads[r].get(field) is not None]
                if not known:
                    return None
                return str(col.ids[max(reversed(known), key=lambda r: col.payloads[r][field])])
            values = column.data[rows]
            rows, values = rows[~np.isnan(values)], values[~np.isnan(values)]
            if not len(rows):
                return None
            # Among equal values the last one inserted wins.
            return str(col.ids[rows[len(values) - 1 - int(np.argmax(values[::-1]))]])

    @property
    def total_points(self) -> int:
        return sum(len(c) for c in self._collections.values())

    def collection_count(self, name: str) -> int:
        col = self._collections.get(name)
        return len(col) if col is not None else 0

    def payload_value_range(self, collection: str, field: str) -> tuple[Any, Any] | None:
        """Return ``(min, max)`` of a payload field across a collection.

        Points missing *field* are skipped; returns ``None`` when nothing
        carries the field (or the collection does not exist).  Cheap stats
        helper — no point copies are made.
        """
        with self._lock:
            col = self._collections.get(collection)
            if col is None:
                return None
            values = [v for p in col.payloads if (v := p.get(field)) is not None]
            if not values:
                return None
            return min(values), max(values)


def _copy_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Deep copy that is cheap for the usual flat payload."""
    return {
        key: value if type(value) in _SCALARS else copy.deepcopy(value)
        for key, value in payload.items()
    }


# ------------------------------------------------------------------
# Filter matching in Python, for values numpy cannot compare exactly
# ------------------------------------------------------------------


def _matches(payload: dict, filters: dict) -> bool:
    """Check if a payload matches all filter conditions."""
    for key, condition in filters.items():
        value = payload.get(key)
        if isinstance(condition, dict):
            if "any" in condition:
                if value not in condition["any"]:
                    return False
            else:
                if "gte" in condition and (value is None or value < condition["gte"]):
                    return False
                if "lte" in condition and (value is None or value > condition["lte"]):
                    return False
                if "lt" in condition and (value is None or value >= condition["lt"]):
                    return False
                if "gt" in condition and (value is None or value <= condition["gt"]):
                    return False
        else:
            if value != condition:
                return False
    return True
