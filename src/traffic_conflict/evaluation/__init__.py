# Copyright (C) 2026 Traffic Conflict Analysis Contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluation metrics and dashcam anomaly/event benchmarks."""

from .dashcam_eval import evaluate_dashcam_events, load_dashcam_events

__all__ = ["evaluate_dashcam_events", "load_dashcam_events"]
