# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from types import SimpleNamespace

import pytest
import torch
from train import CoverageBCE, CoverageModel

from ultralytics.utils.loss import E2ELoss


def test_soft_positives_keep_their_gradient():
    """Keep known negatives and soft positives supervised."""
    logits = torch.zeros(1, 2, 2, requires_grad=True)
    targets = torch.tensor([[[0.2, 0.0], [0.0, 0.0]]])
    bce = CoverageBCE(reduction="none")
    baseline = torch.autograd.grad(bce(logits, targets).sum(), logits)[0]
    bce.coverage = torch.tensor([[False, True]])
    gradient = torch.autograd.grad(bce(logits, targets).sum(), logits)[0]

    torch.testing.assert_close(gradient[0, 0, 0], baseline[0, 0, 0])
    torch.testing.assert_close(gradient[:, :, 1], baseline[:, :, 1])
    assert gradient[0, 1, 0] == 0


@pytest.fixture(scope="module")
def predictions():
    """Produce YOLO26 training outputs for both branches."""
    torch.manual_seed(42)
    model = CoverageModel("yolo26n.yaml", ch=3, nc=3, verbose=False)
    model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, epochs=2)
    with torch.no_grad():
        output = model(torch.rand(2, 3, 64, 64))
    return model, output


@pytest.mark.parametrize("branch", ["one2many", "one2one"])
def test_stock_parity_and_unknown_negatives(predictions, branch):
    """Compare target assignment, loss, and gradients with stock detection."""
    model, output = predictions
    predictions = dict(output[branch])
    scores = predictions["scores"].detach().requires_grad_()
    predictions["scores"] = scores
    stock = getattr(E2ELoss(model), branch)
    masked = getattr(model.init_criterion(), branch)
    batch = {
        "batch_idx": torch.tensor([0.0]),
        "cls": torch.tensor([[1.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.5, 0.5]]),
        "class_coverage": torch.ones(2, 3, dtype=torch.bool),
    }
    assigned, expected, _ = stock.get_assigned_targets_and_loss(predictions, batch)
    _, actual, _ = masked.get_assigned_targets_and_loss(predictions, batch)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected_grad = torch.autograd.grad(expected.sum(), scores)[0]
    actual_grad = torch.autograd.grad(actual.sum(), scores)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    batch["class_coverage"][:, 2] = False
    covered_assigned, loss, _ = masked.get_assigned_targets_and_loss(predictions, batch)
    assert assigned[0].any()
    torch.testing.assert_close(covered_assigned, assigned, rtol=0, atol=0)
    torch.testing.assert_close(loss[[0, 2]], expected[[0, 2]], rtol=0, atol=0)
    assert loss[1] < expected[1]
    gradient = torch.autograd.grad(loss.sum(), scores)[0]
    assert gradient[:, 2].count_nonzero() == 0
    torch.testing.assert_close(gradient[:, :2], expected_grad[:, :2], rtol=0, atol=0)
    assert masked.bce.coverage is None

    batch.update(batch_idx=torch.empty(0), cls=torch.empty(0, 1), bboxes=torch.empty(0, 4))
    _, empty_loss, _ = masked.get_assigned_targets_and_loss(predictions, batch)
    assert empty_loss.isfinite().all()
