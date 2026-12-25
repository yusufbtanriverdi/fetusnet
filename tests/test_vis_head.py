"""Tests for the visibility head and the binary cross entropy loss."""
import pytest
import torch
import torch.nn.functional as F

from net.losses import BinaryCELoss
from net.model.backbone.ResUNet3D import ResUNet3D
from net.model.vis_head import VisibilityHead, attach_vis_head, split_model_output

NUM_LMKS = 5
BATCH = 2


def make_logits_and_targets(batch=4, seed=0):
    """Helper: random visibility logits (B, L, 1) and 0/1 targets (B, L)."""
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(batch, NUM_LMKS, 1, generator=generator) * 3
    targets = torch.randint(0, 2, (batch, NUM_LMKS), generator=generator).float()
    return logits, targets


def test_head_output_shape():
    head = VisibilityHead(NUM_LMKS, hidden_features=8)
    out = head(torch.randn(BATCH, NUM_LMKS, 4, 6, 6))
    assert tuple(out.shape) == (BATCH, NUM_LMKS, 1)


def test_head_rejects_wrong_channel_count():
    head = VisibilityHead(NUM_LMKS, hidden_features=8)
    with pytest.raises(ValueError):
        head(torch.randn(BATCH, NUM_LMKS + 1, 4, 6, 6))


def test_loss_matches_torch_bce_with_logits():
    logits, targets = make_logits_and_targets()
    ours = BinaryCELoss(reduction='none')(logits, targets)
    reference = F.binary_cross_entropy_with_logits(logits, targets.unsqueeze(-1), reduction='none').sum(dim=(1, 2))
    assert torch.allclose(ours, reference, atol=1e-5)


def test_loss_is_finite_for_extreme_logits():
    logits = torch.tensor([[[100.0], [-100.0]]])
    targets = torch.tensor([[0.0, 1.0]])
    assert torch.isfinite(BinaryCELoss()(logits, targets))


def test_loss_gradient_is_sigmoid_minus_target():
    logits, targets = make_logits_and_targets()
    logits.requires_grad_(True)
    BinaryCELoss(reduction='sum')(logits, targets).backward()
    expected = torch.sigmoid(logits.detach()) - targets.unsqueeze(-1)
    assert torch.allclose(logits.grad, expected, atol=1e-5)


def test_lambda_scales_the_loss():
    logits, targets = make_logits_and_targets()
    base = BinaryCELoss(_lambda=1.0)(logits, targets)
    scaled = BinaryCELoss(_lambda=0.25)(logits, targets)
    assert torch.allclose(scaled, 0.25 * base)


def test_attach_keeps_backbone_keys_and_returns_tuple():
    model = ResUNet3D(input_channels=1, output_channels=NUM_LMKS, base_features=4)
    keys_before = set(model.state_dict().keys())
    attach_vis_head(model, NUM_LMKS, hidden_features=8)
    keys_after = set(model.state_dict().keys())
    # The backbone keys stay as they are, the new ones all live under vis_head.
    assert keys_before <= keys_after
    assert all(key.startswith('vis_head.') for key in keys_after - keys_before)
    heatmap_logits, vis_logits = split_model_output(model(torch.randn(BATCH, 1, 32, 32, 32)))
    assert tuple(heatmap_logits.shape) == (BATCH, NUM_LMKS, 32, 32, 32)
    assert tuple(vis_logits.shape) == (BATCH, NUM_LMKS, 1)


def test_split_model_output_of_plain_tensor():
    heatmap_logits, vis_logits = split_model_output(torch.zeros(1, NUM_LMKS, 2, 2, 2))
    assert vis_logits is None
    assert tuple(heatmap_logits.shape) == (1, NUM_LMKS, 2, 2, 2)
