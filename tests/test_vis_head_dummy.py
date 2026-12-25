"""Dummy example: a toy backbone with vis_head and BinaryCELoss on random volumes, trained for a few steps.

Read it as a usage example of the three pieces together: attach_vis_head, split_model_output and BinaryCELoss.
"""
import torch
from torch import nn

from net.losses import BinaryCELoss
from net.model.vis_head import attach_vis_head, split_model_output

NUM_LMKS = 4
BATCH = 4
STEPS = 100


def build_toy_model():
    """Helper: a one conv backbone that maps (B, 1, D, H, W) to heatmap logits (B, L, D, H, W), plus vis_head."""
    backbone = nn.Conv3d(1, NUM_LMKS, kernel_size=3, padding=1)
    return attach_vis_head(backbone, NUM_LMKS, hidden_features=16)


def build_dummy_batch(seed=0):
    """Helper: random volumes and random 0/1 visibility targets of shape (B, L)."""
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(BATCH, 1, 8, 8, 8, generator=generator)
    vis_t = torch.randint(0, 2, (BATCH, NUM_LMKS), generator=generator).float()
    return images, vis_t


def run_training_steps(model, images, vis_t, steps):
    """Helper: train on one fixed batch and return the visibility loss of every step."""
    criterion = BinaryCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        heatmap_logits, vis_logits = split_model_output(model(images))
        loss = criterion(vis_logits, vis_t)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def test_dummy_forward_shapes():
    model = build_toy_model()
    images, vis_t = build_dummy_batch()
    heatmap_logits, vis_logits = split_model_output(model(images))
    assert tuple(heatmap_logits.shape) == (BATCH, NUM_LMKS, 8, 8, 8)
    assert tuple(vis_logits.shape) == (BATCH, NUM_LMKS, 1)


def test_dummy_gradients_reach_head_and_backbone():
    model = build_toy_model()
    images, vis_t = build_dummy_batch()
    _, vis_logits = split_model_output(model(images))
    BinaryCELoss()(vis_logits, vis_t).backward()
    assert model.vis_head.fc1.weight.grad is not None
    assert model.weight.grad is not None


def test_dummy_loss_goes_down_when_overfitting_one_batch():
    torch.manual_seed(0)
    model = build_toy_model()
    images, vis_t = build_dummy_batch()
    losses = run_training_steps(model, images, vis_t, STEPS)
    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < losses[0]
