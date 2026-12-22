# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import pytest
import torch

from ultralytics.utils.metrics import DepthMetrics


@pytest.mark.parametrize(
    ("count", "align", "expected"), [(10, "median", 0.0), (11, "median", 6 / 11), (10, "none", 0.5)]
)
def test_depth_median_alignment(count, align, expected):
    """Even-sample alignment averages the two central depths."""
    preds = torch.tensor([[1.0] * ((count + 1) // 2) + [4.0] * (count // 2)])
    targets = torch.ones_like(preds)
    metrics = DepthMetrics(align=align)
    metrics.update_stats(preds, targets)
    metrics.process()

    assert metrics.delta1 == pytest.approx(expected)
    if count == 10 and align == "median":
        assert metrics.abs_rel == pytest.approx(0.6)
        assert metrics.rmse == pytest.approx(0.6)
