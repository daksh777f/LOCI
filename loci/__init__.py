"""The old name of the ``vestige`` package. Old imports keep working and give the same objects.

``import loci.schema`` returns the module ``vestige.schema`` itself, so classes from both names are
identical. New code should import ``vestige``.
"""

from __future__ import annotations

import sys
import warnings
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
from types import CodeType, ModuleType

import vestige

warnings.warn(
    "the package 'loci' is now called 'vestige'; please change your imports",
    DeprecationWarning,
    stacklevel=2,
)


class _OldName(MetaPathFinder, Loader):
    def find_spec(self, name: str, path: object = None, target: object = None) -> ModuleSpec | None:
        if not name.startswith("loci."):
            return None
        new = find_spec("vestige" + name[4:])
        if new is None:
            return None
        return ModuleSpec(name, self, is_package=new.submodule_search_locations is not None)

    def create_module(self, spec: ModuleSpec) -> ModuleType:
        module = import_module("vestige" + spec.name[4:])
        self._own = module.__spec__
        return module

    def exec_module(self, module: ModuleType) -> None:
        module.__spec__ = self._own  # the import system has just put the old name here
        module.__loader__ = self._own.loader if self._own else None

    def get_code(self, name: str) -> CodeType | None:  # for ``python -m loci.edge.node``
        spec = find_spec("vestige" + name[4:])
        return spec.loader.get_code(spec.name) if spec and spec.loader else None  # type: ignore[attr-defined]


sys.meta_path.insert(0, _OldName())

from vestige import *  # noqa: E402, F403
from vestige import AsyncVestigeClient as AsyncLociClient  # noqa: E402
from vestige import LocalVestigeClient as LocalLociClient  # noqa: E402
from vestige import VestigeClient as LociClient  # noqa: E402

__version__ = vestige.__version__
__all__ = [*vestige.__all__, "AsyncLociClient", "LociClient", "LocalLociClient"]
