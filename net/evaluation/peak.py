import torch


# ---------------------------------------------------------------------------
# Calculations
# ---------------------------------------------------------------------------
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


def soft_coords(heatmaps):
    """
    Soft peak location (center of mass) of every heatmap in one vectorized step.

    The logits are normalized with a softmax over all voxels of each heatmap, which matches
    the softmax cross-entropy loss, and the expected coordinate is taken under that distribution.
    'com' and 'dsnt' are the same quantity, so both use this function.

    Args:
        heatmaps (torch.Tensor): Logits of shape (B, C, D, H, W).

    Returns:
        torch.Tensor: Coordinates of shape (B, C, 3) in (D, H, W) index order, float32.
    """
    B, C, D, H, W = heatmaps.shape
    probs = torch.softmax(heatmaps.reshape(B, C, -1).float(), dim=-1)
    return expected_coords(probs.view(B, C, D, H, W))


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
        # 'com' and 'dsnt': expected coordinate under a softmax over the voxels.
        coords = soft_coords(maps)
    return coords if batched else coords[0]