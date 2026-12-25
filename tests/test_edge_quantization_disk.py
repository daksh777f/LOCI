# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Disk-usage helper used by the edge quantization benchmark."""

from __future__ import annotations

from benchmarks.edge_quantization import dir_bytes


def test_dir_bytes_sums_allocated_file_sizes(tmp_path):
    (tmp_path / "empty").mkdir()
    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "a.bin").write_bytes(b"x" * 4096)
    (nested / "b.bin").write_bytes(b"y" * 8192)

    assert dir_bytes(tmp_path) == 4096 + 8192


def test_dir_bytes_is_zero_for_empty_tree(tmp_path):
    (tmp_path / "empty").mkdir()
    assert dir_bytes(tmp_path) == 0
