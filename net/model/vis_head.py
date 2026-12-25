"""Visibility head: one logit per landmark, added on top of a backbone without editing the backbone."""
import torch
from torch import nn


def check_num_channels(heatmap_logits, num_landmarks):
    """Helper for VisibilityHead.forward: channel i of the heatmaps is landmark i, so the counts must match."""
    if heatmap_logits.shape[1] != num_landmarks:
        raise ValueError(
            f"The heatmaps have {heatmap_logits.shape[1]} channels, the visibility head expects {num_landmarks} landmarks."
        )


class VisibilityHead(nn.Module):
    """
    Global pool over the final conv output (the heatmap logits), then two fully connected layers.

    Input:  heatmap logits of shape (B, L, D, H, W).
    Output: visibility logits of shape (B, L, 1). Entry [b, i, 0] pairs with vis_t[b, i], the landmark lmks[i].
    """

    def __init__(self, num_landmarks, hidden_features=64):
        super().__init__()
        self.num_landmarks = num_landmarks
        # Global average pool over the three spatial axes: (B, L, D, H, W) to (B, L, 1, 1, 1).
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Linear(num_landmarks, hidden_features)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden_features, num_landmarks)

    def forward(self, heatmap_logits):
        check_num_channels(heatmap_logits, self.num_landmarks)
        pooled = self.pool(heatmap_logits).flatten(start_dim=1)  # (B, L)
        logits = self.fc2(self.act(self.fc1(pooled)))            # (B, L)
        return logits.unsqueeze(-1)                              # (B, L, 1)


def add_vis_logits_hook(module, inputs, output):
    """Helper for attach_vis_head: forward hook that returns (heatmap logits, visibility logits)."""
    return output, module.vis_head(output)


def attach_vis_head(model, num_landmarks, hidden_features=64):
    """
    Add a visibility head to a backbone without changing the backbone code.

    The head becomes model.vis_head, so its weights are saved as 'vis_head.*' next to the unchanged backbone keys.
    After this call model(x) returns a tuple (heatmap_logits, vis_logits). Call it before moving the optimizer setup,
    so the new parameters are part of model.parameters().
    """
    device = next(model.parameters()).device
    model.vis_head = VisibilityHead(num_landmarks, hidden_features).to(device)
    model.register_forward_hook(add_vis_logits_hook)
    return model


def split_model_output(output):
    """
    Split a model output into (heatmap logits, visibility logits).

    A plain backbone returns a tensor, so the visibility logits are None. A model with a head returns a tuple.
    """
    if isinstance(output, tuple):
        return output
    return output, None
