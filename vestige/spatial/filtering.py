"""Exact payload filtering for spatiotemporal query results."""

from __future__ import annotations

from typing import Any, Literal

from vestige.spatial.hilbert import SpatialBounds

SpatialIndex = Literal["range", "hilbert"]

#: Payload fields a spatial box is matched against.
AXES = ("x", "y", "z")


def resolve_spatial_index(requested: str | None, *, adaptive: bool) -> SpatialIndex:
    """Pick how spatial boxes are pre-filtered.

    ``"range"`` (the default) sends the box as plain x, y and z ranges.
    ``"hilbert"`` adds a Hilbert bucket condition on top. Both return the same
    memories; the bucket condition was slower at every size measured
    (docs/FILTER_STRATEGIES.md). Adaptive resolution only exists for buckets,
    so ``adaptive=True`` selects them unless the caller says otherwise.
    """
    if requested is None:
        return "hilbert" if adaptive else "range"
    if requested not in ("range", "hilbert"):
        raise ValueError(f"spatial_index must be 'range' or 'hilbert', got {requested!r}")
    if requested == "range" and adaptive:
        raise ValueError("adaptive=True needs spatial_index='hilbert'")
    return "range" if requested == "range" else "hilbert"


def box_ranges(spatial_bounds: SpatialBounds | dict) -> dict[str, tuple[float, float]]:
    """Inclusive ``(low, high)`` per axis; missing dict keys default to [0, 1]."""
    b = (
        spatial_bounds
        if isinstance(spatial_bounds, SpatialBounds)
        else SpatialBounds.from_dict(spatial_bounds)
    )
    return {"x": (b.x_min, b.x_max), "y": (b.y_min, b.y_max), "z": (b.z_min, b.z_max)}


def exact_payload_match(
    payload: dict[str, Any],
    spatial_bounds: SpatialBounds | dict | None = None,
    time_window_ms: tuple[int, int] | None = None,
    min_confidence: float | None = None,
) -> bool:
    """Return True when a payload satisfies the exact requested bounds."""
    if min_confidence is not None:
        conf = payload.get("confidence")
        if conf is None or conf < min_confidence:
            return False

    if spatial_bounds is not None:
        bounds = (
            spatial_bounds
            if isinstance(spatial_bounds, SpatialBounds)
            else SpatialBounds.from_dict(spatial_bounds)
        )
        x = payload.get("x")
        y = payload.get("y")
        z = payload.get("z")
        if x is None or y is None or z is None:
            return False
        if not (bounds.x_min <= x <= bounds.x_max):
            return False
        if not (bounds.y_min <= y <= bounds.y_max):
            return False
        if not (bounds.z_min <= z <= bounds.z_max):
            return False

    if time_window_ms is not None:
        ts = payload.get("timestamp_ms")
        if ts is None:
            return False
        start_ms, end_ms = time_window_ms
        if not (start_ms <= ts <= end_ms):
            return False

    return True
