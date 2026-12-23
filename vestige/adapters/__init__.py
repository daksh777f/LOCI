"""World model adapters for Vestige.

Ready-to-use integrations for converting world model outputs
into WorldState objects for storage in Vestige.
"""

from vestige.adapters.dreamer import DreamerV3Adapter
from vestige.adapters.generic import GenericAdapter
from vestige.adapters.vjepa2 import VJEPA2Adapter

__all__ = [
    "DreamerV3Adapter",
    "GenericAdapter",
    "VJEPA2Adapter",
]
