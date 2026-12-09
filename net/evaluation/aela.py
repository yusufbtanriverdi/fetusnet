import matplotlib.pyplot as plt
import torch

from net.evaluation.peak import get_peak_location


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------
def plot_aela_figure(radii, edr, save_dir='average_expected_local_accuracy.png', show=False):
    """
    Plot the average expected local accuracy (AELA) figure.

    Args:
        radii (list or torch.Tensor): Radii in mm of the balls around the ground truth.
        edr (list or torch.Tensor): Average expected local accuracy values in mm.
        save_dir (str): Path to save the figure.
    """
    # A random point in a ball of radius r is 3/4 r away from its center on average.
    upper_limit = [0.75 * r for r in radii]

    plt.figure(figsize=(10, 6))
    plt.plot(radii, edr, label='Detector')
    plt.plot(radii, upper_limit, linestyle='--', color='blue', label='Upper Limit')
    plt.legend(loc='best')
    plt.xlabel('Radius (mm)')
    plt.ylabel('Average Expected Local Accuracy (AELA)')
    plt.yscale('log')
    plt.grid(True)

    if save_dir:
        plt.savefig(save_dir)

    if show:
        plt.show()

    plt.close()  # Free memory


def convert_radii_to_voxels(radii_mm, spacing):
    """
    Convert ball radii in mm to integer ball radii in voxels.

    Args:
        radii_mm (torch.Tensor): Ball radii in mm, shape (R,).
        spacing (float): Isotropic voxel size in mm.

    Returns:
        list: R integer radii in voxels.
    """
    return [int(r / spacing) for r in radii_mm]


def mask_outside_radius(heatmap, distance_map, radius):
    """
    Remove everything farther than a radius from the landmark, so the peak cannot leave the ball.

    Voxels outside get -inf, not 0: logits can be negative, and a zero would then beat every
    voxel inside the ball in the argmax. -inf also gets zero weight in the softmax of com and dsnt.

    Args:
        heatmap (torch.Tensor): Logits of shape (1, D, H, W).
        distance_map (torch.Tensor): Distance in voxels to the landmark, shape (D, H, W).
        radius (int): Radius in voxels.

    Returns:
        torch.Tensor: Logits of shape (1, D, H, W), -inf outside the ball.
    """
    return heatmap.masked_fill(distance_map > radius, -torch.inf)


def compute_radius_error(heatmap, target_coord, distance_map, radius, spacing, detector, device):
    """
    Error in mm of the peak found inside a ball of the given radius around the target.

    Returns:
        float: Euclidean distance in mm between the restricted peak and the target.
    """
    roi = mask_outside_radius(heatmap, distance_map, radius)
    peak_coord = get_peak_location(roi, method=detector, mean_multi_peak=False).to(device)[0]
    return torch.norm((peak_coord - target_coord) * spacing).item()


def compute_aela(
    output,
    target_coord,
    distance_map,
    spacing,
    radii,
    device,
    save_dir='curve.png',
    detector='argmax',
    show=False
):
    """
    Compute the average expected local accuracy (AELA) curve of one landmark.

    For each ball radius, the peak is searched only inside a ball around the ground truth,
    and the error in mm of that restricted peak is recorded. Position k holds the error for
    radii[k]. A ball smaller than one voxel has no valid prediction, its error is set to 0.

    Args:
        output (torch.Tensor): Logits of one landmark, shape (1, D, H, W).
        target_coord (torch.Tensor): Ground truth voxel coordinate, shape (3,).
        distance_map (torch.Tensor): Distance in voxels to the landmark, shape (D, H, W).
        spacing (float): Isotropic voxel size in mm.
        radii (torch.Tensor): Ball radii in mm, shape (R,).
        device (str or torch.device): Device of the coordinates.
        save_dir (str): Path to save the figure, used only if show is True.
        detector (str): Peak detector: 'argmax', 'com' or 'dsnt'.
        show (bool): Plot the curve.

    Returns:
        torch.Tensor: Error in mm for each radius, shape (R,).
    """
    voxel_radii = convert_radii_to_voxels(radii, spacing)
    errors = torch.zeros(len(voxel_radii), dtype=torch.float32)

    for ind, radius in enumerate(voxel_radii):
        if radius == 0:
            continue
        errors[ind] = compute_radius_error(
            output, target_coord, distance_map, radius, spacing, detector, device
        )

    if show:
        plot_aela_figure(radii, errors.tolist(), save_dir=save_dir, show=True)

    return errors
