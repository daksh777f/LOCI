"""Temporal epoch logic, decay, retention, and consolidation utilities."""

from vestige.temporal.consolidation import (
    ConsolidationPolicy,
    coarse_id,
    coarse_time_range,
    consolidate_states,
    data_collection_name,
    epochs_to_consolidate,
    fold_cutoff_ms,
    summary_collection_name,
)
from vestige.temporal.decay import apply_decay, decay_score
from vestige.temporal.retention import RetentionManager, RetentionPolicy, retention_cutoff_ms
from vestige.temporal.sharding import epoch_id, epochs_in_range

__all__ = [
    "apply_decay",
    "coarse_id",
    "coarse_time_range",
    "consolidate_states",
    "ConsolidationPolicy",
    "data_collection_name",
    "decay_score",
    "epoch_id",
    "epochs_in_range",
    "epochs_to_consolidate",
    "fold_cutoff_ms",
    "retention_cutoff_ms",
    "RetentionManager",
    "RetentionPolicy",
    "summary_collection_name",
]
