# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""A device process reports its memory on every operating system, also on Windows."""

from __future__ import annotations

import pytest


def test_memory_of_this_process_is_plausible():
    pytest.importorskip("qdrant_edge")
    from vestige.edge.node import rss_mb

    assert 10 < rss_mb() < 100_000
