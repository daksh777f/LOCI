"""Settings from the environment.

The project was called LOCI before. A setting that still has its old name (``LOCI_API_KEY`` for
``VESTIGE_API_KEY``) keeps working; the new name wins when both are set.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import overload


@overload
def setting(name: str, default: str, where: Mapping[str, str] | None = None) -> str: ...
@overload
def setting(
    name: str, default: None = None, where: Mapping[str, str] | None = None
) -> str | None: ...
def setting(
    name: str, default: str | None = None, where: Mapping[str, str] | None = None
) -> str | None:
    """Value of ``name``, else of its old ``LOCI_`` name, else ``default``."""
    old = "LOCI_" + name.removeprefix("VESTIGE_")
    where = os.environ if where is None else where
    return where.get(name, where.get(old, default))
