# SPDX-FileCopyrightText: 2026 Daksh Goel
# SPDX-License-Identifier: Apache-2.0
"""Mission-control web UI for the Vestige edge fleet (FastAPI + a single static page)."""

from vestige.edge.ui.app import create_app

__all__ = ["create_app"]
