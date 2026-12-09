import torch
from torch.nn import functional as F


def dsnt_3d_separable(probs, device, dtype):
    # spacing: (dz, dy, dx) in real physical units
    _, _, D, H, W = probs.shape
    # marginals
    p_z = probs.sum(dim=(3, 4))  # [B, C, D]
    p_y = probs.sum(dim=(2, 4))  # [B, C, H]
    p_x = probs.sum(dim=(2, 3))  # [B, C, W]

    z_coords = torch.arange(D, device=device, dtype=dtype)
    y_coords = torch.arange(H, device=device, dtype=dtype)
    x_coords = torch.arange(W, device=device, dtype=dtype)

    x = (p_x * x_coords.view(1, 1, W)).sum(dim=-1)
    y = (p_y * y_coords.view(1, 1, H)).sum(dim=-1)
    z = (p_z * z_coords.view(1, 1, D)).sum(dim=-1)

    coords = torch.stack([x, y, z], dim=-1)
    return coords


def _softmax(volume):
    C, D, H, W = volume.shape
    # Apply softmax over voxel domain.
    voxels = volume.reshape(C, -1) # Reshape to voxels
    probs = F.softmax(voxels, dim=-1).view(C, D, H, W)
    return probs

def _sigmoid(volume):
    return F.sigmoid(volume)

def expected_coords(weights):
    """
    Expected voxel coordinate under a normalized weight map, from per-axis marginals.

    Args:
        weights (torch.Tensor): Weights of shape (B, C, D, H, W), summing to 1 over (D, H, W).

    Returns:
        torch.Tensor: Coordinates of shape (B, C, 3) in (D, H, W) index order.
    """
    _, _, D, H, W = weights.shape
    p_d = weights.sum(dim=(3, 4))  # (B, C, D)
    p_h = weights.sum(dim=(2, 4))  # (B, C, H)
    p_w = weights.sum(dim=(2, 3))  # (B, C, W)
    axes = [(p_d, D), (p_h, H), (p_w, W)]
    coords = [(p * torch.arange(n, device=p.device, dtype=p.dtype)).sum(dim=-1) for p, n in axes]
    return torch.stack(coords, dim=-1)


def argmax_coords(heatmaps, mean_multi_peak=True):
    """
    Peak voxel of every heatmap of every sample in one vectorized step.

    Args:
        heatmaps (torch.Tensor): Logits of shape (B, C, D, H, W).
        mean_multi_peak (bool): If True, tied maxima are averaged. If False, the first one is used.

    Returns:
        torch.Tensor: Coordinates of shape (B, C, 3) in (D, H, W) index order, float32.
    """
    B, C, D, H, W = heatmaps.shape
    flat = heatmaps.reshape(B, C, -1)

    if not mean_multi_peak:
        # torch.argmax returns the first maximum, then the flat index is unraveled.
        idx = flat.argmax(dim=-1)
        coords = torch.stack([idx // (H * W), (idx // W) % H, idx % W], dim=-1)
        return coords.float()

    # Mark every voxel that equals the maximum, so ties get equal weight.
    is_peak = (flat == flat.amax(dim=-1, keepdim=True)).float()
    n_peaks = is_peak.sum(dim=-1, keepdim=True)
    if (n_peaks == 0).any():
        raise ValueError("No peaks found in the heatmap. Check the input for NaN values.")
    return expected_coords((is_peak / n_peaks).view(B, C, D, H, W))


def get_peak_location(heatmap, method, **args):
    """
    Extract landmark peak locations from heatmaps.

    Args:
        heatmap (torch.Tensor): Logits of shape (C, D, H, W) or (B, C, D, H, W).
        method (str): 'argmax', 'com' or 'dsnt'.
        mean_multi_peak (bool, optional): argmax only. Average tied maxima. Default is True.

    Returns:
        torch.Tensor: Coordinates of shape (C, 3), or (B, C, 3) for a batched input.
    """
    if method not in ['argmax', 'com', 'dsnt']:
        raise ValueError(f"Unsupported method: {method}. Use 'argmax', 'com' or 'dsnt'.")
    batched = heatmap.dim() == 5
    maps = heatmap if batched else heatmap.unsqueeze(0)

    if method == 'argmax':
        # Works on raw logits: the sigmoid is monotonic, so it cannot change the peak.
        coords = argmax_coords(maps, mean_multi_peak=args.get('mean_multi_peak', True))
    else:
        # Soft methods still use the per-landmark path (to be vectorized separately).
        B, C = maps.shape[:2]
        probs = _sigmoid(maps)
        coords = torch.zeros((B, C, 3), dtype=torch.float32)
        for b in range(B):
            for c in range(C):
                coords[b, c] = get_peak_location_single(probs[b, c], method)
    return coords if batched else coords[0]


def get_peak_location_single(probs, method):
    """Extract the soft peak location ('com' or 'dsnt') of a single (D, H, W) map."""
    if method == 'com':
        D, H, W = probs.shape
        # Compute soft center-of-mass for smoother localization
        grid = torch.meshgrid(torch.arange(D, device=probs.device),
                              torch.arange(H, device=probs.device),
                              torch.arange(W, device=probs.device), indexing='ij')
        grid = torch.stack(grid, dim=-1).float()  # Shape (D, H, W, 3)
        # softmax over voxel domain: do reshape softmax for stability & correctness
        weighted = probs.unsqueeze(-1) * grid
        # plot_3d_matrices(probs, weighted[: ,: ,: , 0], weighted[:, :, :, 1], weighted[:, :, :, 2], titles=['Probabilities', 'Weighted X', 'Weighted Y', 'Weighted Z'])
        # Weighted sum of coordinates by probability
        com = weighted.sum(dim=(0, 1, 2))
        return com

    if method == 'dsnt':
        # probs = to_probability_distributions(heatmap)
        coords = dsnt_3d_separable(probs, probs.device, probs.dtype)  # Use DSNT to get coordinates
        return coords