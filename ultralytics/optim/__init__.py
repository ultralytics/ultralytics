# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Optimizers for Ultralytics model training."""

import ultralytics.utils  # noqa: F401 - initialize torch before direct imports on glibc >= 2.41

from .muon import MuSGD

__all__ = ["MuSGD"]
