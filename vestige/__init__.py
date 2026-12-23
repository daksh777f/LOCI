"""Vestige — spatial memory for Physical AI: a 4D spatiotemporal vector memory for world models."""

from vestige.async_client import AsyncVestigeClient
from vestige.client import VestigeClient
from vestige.local_client import LocalVestigeClient, QueryStats
from vestige.retrieval.predict import PredictRetrieveResult, PredictThenRetrieve
from vestige.schema import ScoredWorldState, WorldState
from vestige.spatial.adaptive import DensityStats
from vestige.spatial.hilbert import HilbertIndex, SpatialBounds
from vestige.temporal.consolidation import ConsolidationPolicy

__all__ = [
    "AsyncVestigeClient",
    "ConsolidationPolicy",
    "DensityStats",
    "HilbertIndex",
    "VestigeClient",
    "LocalVestigeClient",
    "PredictRetrieveResult",
    "PredictThenRetrieve",
    "QueryStats",
    "ScoredWorldState",
    "SpatialBounds",
    "WorldState",
]
__version__ = "0.4.0"
