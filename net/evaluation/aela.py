import matplotlib.pyplot as plt
import torch

from net.evaluation.peak import get_peak_location


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------
def plot_aela_figure(diameters, edr, save_dir='average_expected_local_accuracy.png', show=False):
    """
    Plot the average expected local accuracy (AELA) figure.

    Args:
        diameters (list or torch.Tensor): Diameters in mm of the balls around the ground truth.
        edr (list or torch.Tensor): Average expected local accuracy values in mm.
        save_dir (str): Path to save the figure.
    """
    # A random point in a ball of radius r is 3/4 r away from its center on average.
    # The ball radius is half of the plotted diameter.
    upper_limit = [0.75 * d / 2 for d in diameters]

    plt.figure(figsize=(10, 6))
    plt.plot(diameters, edr, label='Detector')
    plt.plot(diameters, upper_limit, linestyle='--', color='blue', label='Upper Limit')
    plt.legend(loc='best')
    plt.xlabel('Ball diameter (mm)')
    plt.ylabel('Average Expected Local Accuracy (AELA)')
    plt.yscale('log')
    plt.grid(True)

    if save_dir:
        plt.savefig(save_dir)

    if show:
        plt.show()

    plt.close()  # Free memory


def convert_diameters_to_voxel_radii(diameters_mm, spacing):
    """
    Convert ball diameters in mm to integer ball radii in voxels.

    Args:
        diameters_mm (torch.Tensor): Ball diameters in mm, shape (R,).
        spacing (float): Isotropic voxel size in mm.

    Returns:
        list: R integer radii in voxels, the radius being half of the diameter.
    """
    return [int(d / 2 / spacing) for d in diameters_mm]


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
    diameters,
    device,
    save_dir='curve.png',
    detector='argmax',
    show=False
):
    """
    Compute the average expected local accuracy (AELA) curve of one landmark.

    For each ball diameter, the peak is searched only inside a ball around the ground truth,
    and the error in mm of that restricted peak is recorded. Position k holds the error for
    diameters[k]. A ball smaller than one voxel has no valid prediction, its error is set to 0.

    Args:
        output (torch.Tensor): Logits of one landmark, shape (1, D, H, W).
        target_coord (torch.Tensor): Ground truth voxel coordinate, shape (3,).
        distance_map (torch.Tensor): Distance in voxels to the landmark, shape (D, H, W).
        spacing (float): Isotropic voxel size in mm.
        diameters (torch.Tensor): Ball diameters in mm, shape (R,).
        device (str or torch.device): Device of the coordinates.
        save_dir (str): Path to save the figure, used only if show is True.
        detector (str): Peak detector: 'argmax', 'com' or 'dsnt'.
        show (bool): Plot the curve.

    Returns:
        torch.Tensor: Error in mm for each diameter, shape (R,).
    """
    voxel_radii = convert_diameters_to_voxel_radii(diameters, spacing)
    errors = torch.zeros(len(voxel_radii), dtype=torch.float32)

    for ind, radius in enumerate(voxel_radii):
        if radius == 0:
            continue
        errors[ind] = compute_radius_error(
            output, target_coord, distance_map, radius, spacing, detector, device
        )

    if show:
        plot_aela_figure(diameters, errors.tolist(), save_dir=save_dir, show=True)

    return errors
