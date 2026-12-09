import gc
import os
import random
import warnings
from dataclasses import dataclass

import matplotlib.pyplot as plt
import nrrd
import numpy as np
import pandas as pd
import torch
import wandb
from tqdm import tqdm

from dataset.utils.toolbox import get_table_template, save_landmarks
from doc.info.template import create_template
from net.loss.losses import EucEMDLoss, SoftmaxCELoss, SSELoss
from net.plot.heatmaps import plot_heatmaps_slices_from_coord

# Sample id that is always plotted when save_figures is on (debugging aid).
DEBUG_PLOT_NSID = 666
# Probability of plotting any other visible landmark when save_figures is on.
PLOT_PROBABILITY = 0.02
# Run the garbage collector every this many batches.
GC_EVERY = 50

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

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def compute_batch_loss(outputs, targets, criteria, multi_loss):
    """
    Compute the total loss of one batch.

    Args:
        outputs (torch.Tensor): Model predictions.
        targets (torch.Tensor): Ground truth targets.
        criteria (list): Loss modules, each called as criterion(outputs, targets).
        multi_loss (callable or None): Multi-noise loss that merges the list of losses.

    Returns:
        torch.Tensor: Scalar loss.
    """
    losses = [criterion(outputs, targets) for criterion in criteria]
    return multi_loss(losses) if multi_loss else sum(losses)


def compute_landmark_errors(pred_coords, target_coords, spacings, lmks, vis_t, check_vis):
    """
    Compute the Euclidean error in mm of every landmark of every sample in one vectorized step.

    Args:
        pred_coords (torch.Tensor): Predicted voxel coordinates, shape (B, L, 3).
        target_coords (torch.Tensor): Ground truth voxel coordinates, shape (B, L, 3).
        spacings (torch.Tensor): Voxel size in mm per axis, shape (3,) shared by the batch
            or (B, 3) per sample. Anisotropy is supported.
        lmks (list): Landmark names, length L.
        vis_t (torch.Tensor): Visibility tensor, shape (L,) shared by the batch or (B, L),
            1 if annotated else 0.
        check_vis (bool): If True, non-annotated landmarks become NaN.

    Returns:
        list: One dict per sample, {"dmean_<lmk>": error in mm}, length B.
    """
    # Scale each axis to mm before taking the norm.
    spacings = torch.as_tensor(spacings, dtype=pred_coords.dtype, device=pred_coords.device)
    if spacings.dim() == 2:
        spacings = spacings.unsqueeze(1)  # (B, 1, 3) broadcasts over landmarks.
    errors = torch.norm((pred_coords - target_coords) * spacings, dim=-1)  # (B, L)
    if check_vis:
        # Mask non-annotated landmarks with NaN in a single operation.
        errors = errors.masked_fill(~torch.as_tensor(vis_t, device=errors.device).bool(), torch.nan)
    keys = [f"dmean_{lmk}" for lmk in lmks]
    return [dict(zip(keys, sample_errors)) for sample_errors in errors.cpu().tolist()]


def compute_sample_aela(output_heatmap, target_coords, distance_map, lmks, vis_t,
                        check_vis, spacing, diameters, detector, device):
    """
    Compute the AELA curve of every landmark of one sample.

    Returns:
        torch.Tensor: Curves of shape (L, len(diameters)). Non-scored landmarks are NaN.
    """
    curves = torch.full((len(lmks), len(diameters)), torch.nan)
    # Landmarks to score: all of them, or only the annotated ones.
    scored = vis_t.bool().tolist() if check_vis else [True] * len(lmks)
    for i in range(len(lmks)):
        if not scored[i]:
            continue
        curves[i] = compute_aela(
            output_heatmap[i].unsqueeze(0), target_coords[i], distance_map[i],
            spacing=spacing, diameters=diameters, save_dir=None,
            detector=detector, show=False, device=device,
        )
    return curves


def should_plot_landmark(nsid, save_figures):
    """Decide whether to plot the loss maps of a landmark (random or debug sample)."""
    return save_figures and (random.random() < PLOT_PROBABILITY or nsid == DEBUG_PLOT_NSID)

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

# ---------------------------------------------------------------------------
# Evaluation recorder (only used when eval=True)
# ---------------------------------------------------------------------------
@dataclass
class SampleRecord:
    """Everything the recorder needs to know about one sample, with the batch axis removed."""
    nsid: object            # Sample id.
    spacings: torch.Tensor  # (3,) voxel size in mm per axis.
    vis_t: torch.Tensor     # (L,) 1 if annotated else 0.
    target_coords: torch.Tensor  # (L, 3) ground truth voxel coordinates.
    pred_coords: torch.Tensor    # (L, 3) predicted voxel coordinates.
    row: dict               # Scores of this sample, as stored in the epoch table.


def get_isotropic_spacing(spacings):
    """
    Reduce per-axis spacings to the scalar that compute_aela needs.

    Args:
        spacings (torch.Tensor): Voxel size in mm per axis, shape (3,).

    Returns:
        float: Spacing of the first axis. Warns if the voxels are anisotropic.
    """
    if not torch.allclose(spacings, spacings[0].expand_as(spacings)):
        warnings.warn(f"AELA assumes isotropic voxels, got spacings {spacings.tolist()}.")
    return float(spacings[0])


class EvalRecorder:
    """Collects AELA curves and writes every evaluation artifact of an epoch. One sample at a time."""

    def __init__(self, lmks, num_samples, experiment_dir, device, detector, check_vis, options):
        self.lmks = lmks
        self.device = device
        self.detector = detector
        self.check_vis = check_vis
        self.radius_num = options.get('radius_num', 100)
        self.radius_eval = options.get('radius_eval', 40)
        self.save_targets = options.get('save_targets', False)
        self.save_outputs = options.get('save_outputs', False)
        self.save_figures = options.get('save_figures', False)
        self.loss_params = options.get('loss_params')

        self.output_dir = os.path.join(experiment_dir, "eval")
        os.makedirs(self.output_dir, exist_ok=True)
        # Ball diameters in mm, the x-axis of every curve.
        self.diameters = torch.linspace(0, self.radius_eval, self.radius_num)

        # NaN (not zero) so skipped samples do not bias the nanmean of the curves.
        self.curves = torch.full((len(lmks), num_samples, self.radius_num), torch.nan)

        # Loss modules for the figures are built once, not per plotted landmark.
        if self.save_figures:
            self.sse = SSELoss(**self.loss_params)
            self.sce = SoftmaxCELoss(**self.loss_params)
            self.emd = EucEMDLoss(**self.loss_params)

    def update(self, sample_ind, sample, outputs, targets):
        """
        Record and save everything needed for one sample.

        Args:
            sample_ind (int): Position of the sample in the loader, its row in the curves.
            sample (SampleRecord): Per-sample values without the batch axis.
            outputs (torch.Tensor): Logits of shape (1, L, D, H, W).
            targets (torch.Tensor): Targets of shape (1, L, 2, D, H, W), heatmap and distance map.
        """
        self.save_landmark_files(sample)
        self.record_aela(sample_ind, sample, outputs[0], targets[0, :, 1])

        # Probability maps are used for figures and saved heatmaps.
        probs = torch.sigmoid(outputs[0])
        self.save_heatmaps(sample, probs, targets[0, :, 0])
        self.plot_loss_maps(sample, probs, outputs, targets)

    def save_landmark_files(self, sample):
        """Write the predicted landmarks as table and as .fcsv for 3D Slicer."""
        # Label rows with the predicted landmarks, in the same order as pred_coords.
        template_table = get_table_template(lmk_list=self.lmks)
        save_landmarks(
            sample.pred_coords.cpu().numpy() * np.asarray(sample.spacings, dtype=float),
            template_table,
            os.path.join(self.output_dir, f"{sample.nsid}.csv"),
            os.path.join(self.output_dir, f"{sample.nsid}.fcsv"),
        )

    def record_aela(self, sample_ind, sample, output_heatmap, distance_map):
        """Compute the AELA curve of every landmark of the sample and store it."""
        self.curves[:, sample_ind, :] = compute_sample_aela(
            output_heatmap, sample.target_coords, distance_map, self.lmks, sample.vis_t,
            self.check_vis, get_isotropic_spacing(sample.spacings), self.diameters,
            self.detector, self.device,
        )

    def save_heatmaps(self, sample, probs, target_heatmap):
        """Write predicted and target heatmaps as NRRD files."""
        if not (self.save_outputs or self.save_targets):
            return
        template = create_template(sample.spacings)
        for i, lmk in enumerate(self.lmks):
            if self.save_outputs:
                nrrd.write(os.path.join(self.output_dir, f"{sample.nsid}_{lmk}_output.nrrd"),
                           probs[i].cpu().numpy(), header=template)
            if self.save_targets:
                nrrd.write(os.path.join(self.output_dir, f"{sample.nsid}_{lmk}_target.nrrd"),
                           target_heatmap[i].cpu().numpy(), header=template)

    def plot_loss_maps(self, sample, probs, outputs, targets):
        """Plot prediction, target and loss component maps for randomly selected landmarks."""
        if not self.save_figures:
            return
        selected = [
            i for i in range(len(self.lmks))
            if sample.vis_t[i] > 0 and should_plot_landmark(sample.nsid, self.save_figures)
        ]
        if not selected:
            return

        # Loss component maps are computed once for all selected landmarks.
        target_heatmap = targets[0, :, 0]
        distance_map = targets[0, :, 1]
        euc_distance = self.sse.formula(outputs, targets).squeeze(0)
        sce_contribution = (self.sce.formula(outputs, targets) / targets[:, :, 0]).squeeze(0)
        distance_penalty = self.emd.formula(outputs, targets).squeeze(0)

        for i in selected:
            lmk = self.lmks[i]
            plot_heatmaps_slices_from_coord(
                [
                    probs[i],
                    target_heatmap[i],
                    distance_map[i].pow(self.loss_params['w']),
                    euc_distance[i],
                    sce_contribution[i],
                    distance_penalty[i],
                ],
                coord_tensor=sample.target_coords[i].cpu().numpy(),
                argmax_tensor=sample.pred_coords[i].cpu().numpy(),
                titles=[
                    f"{lmk} Predicted (d_mean = {sample.row[f'dmean_{lmk}']:.2f})",
                    f"{lmk} Target",
                    f"{lmk} Distance Matrix",
                    f"{lmk} Squared Errors Map",
                    f"{lmk} Softmax CE Map",
                    f"{lmk} Distance Penalty",
                ],
                save_figs=True,
                save_path=os.path.join(self.output_dir, f"{sample.nsid}_{lmk}_fig"),
            )

    def finalize(self):
        """Average the curves over samples, then save them as CSV and PNG per landmark."""
        for i, lmk in enumerate(self.lmks):
            mean_curve = self.curves[i].nanmean(dim=0)
            np.savetxt(os.path.join(self.output_dir, f"{lmk}_curve_mean.csv"), mean_curve, delimiter=",")
            plot_aela_figure(self.diameters, mean_curve,
                             save_dir=os.path.join(self.output_dir, f"{lmk}_curve_mean.png"))
        gc.collect()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def log_step_to_wandb(loss_value, avg_loss, dmean, wandb_steps):
    """Log one validation step to Weights & Biases and advance the step counter."""
    wandb.log({
        'val/step_loss': loss_value,
        'val/mean_loss': avg_loss,
        'val/dmean': dmean,
        'val/step': wandb_steps['val_loss'],
    })
    wandb_steps['val_loss'] += 1
    return wandb_steps


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def infer_one_ep(model, loader, criteria, multi_loss, device, wandb_steps, use_wandb, detector, progress_bar,
                 lmks, experiment_dir, check_vis, eval, **kwargs):
    """
    Perform inference for one epoch, optionally with the full evaluation pipeline.

    Args:
        model (torch.nn.Module): The model to validate.
        loader (DataLoader): DataLoader. Any batch size works, except eval=True which needs 1.
        criteria (list): Loss modules.
        multi_loss (callable or None): Multi-noise loss that merges the losses.
        device (str or torch.device): Device to run the model on.
        wandb_steps (dict): Weights & Biases step counters.
        use_wandb (bool): Whether to log to Weights & Biases.
        detector (str): Peak detector: 'argmax', 'com' or 'dsnt'.
        progress_bar (bool): Whether to display a progress bar.
        lmks (list): Landmark names.
        experiment_dir (str): Experiment directory. Outputs go to <experiment_dir>/eval when eval=True.
        check_vis (bool): Score only landmarks annotated in each sample.
        eval (bool): Whether to save outputs, AELA curves and figures.
        **kwargs: radius_num, radius_eval, save_targets, save_outputs, save_figures, loss_params.

    Returns:
        float: Average loss over processed samples.
        dict: Updated wandb_steps.
        pd.DataFrame: One row per sample with nsid, loss, dmean and dmean_<lmk> columns.
    """
    # Set the model on evaluation mode
    model.eval()

    # Initialize running loss
    running_loss = 0.0

    # Create a progress bar for the DataLoader
    t = tqdm(loader, desc="Validating...", total=len(loader)) if progress_bar else loader

    n_samples = 0
    ep_scores = []
    recorder = None

    if eval:
        recorder = EvalRecorder(lmks, len(loader.dataset), experiment_dir, device, detector, check_vis, kwargs)

    with torch.inference_mode():
        for ind, batch in enumerate(t):
            # Everything below works on whole batches of size B.
            images = batch['image']['data'].to(device)
            targets = batch['target'].to(device)
            batch_size = len(images)
            spacings = batch['spacings']  # (B, 3) voxel size in mm per axis.
            nsids = batch['name']         # B sample ids.
            vis_t = batch['vis_t']        # (B, L) 1 if annotated else 0.

            # Forward pass and loss. The loss is a batch mean, so weight it by the batch size.
            outputs = model(images)
            loss = compute_batch_loss(outputs, targets, criteria, multi_loss)
            loss_value = loss.item()
            running_loss += loss_value * batch_size
            n_samples += batch_size
            avg_loss = running_loss / n_samples

            # Landmark localization error in mm: one dict of scores per sample.
            pred_coords = get_peak_location(outputs, detector).to(device)  # (B, L, 3)
            target_coords = batch['coords'].to(device)                     # (B, L, 3)
            landmark_scores = compute_landmark_errors(
                pred_coords, target_coords, spacings, lmks, vis_t, check_vis
            )
            dmeans = [np.nanmean(list(scores.values())) for scores in landmark_scores]
            rows = [
                {'nsid': nsid, 'loss': loss_value, 'dmean': dmean, **scores}
                for nsid, dmean, scores in zip(nsids, dmeans, landmark_scores)
            ]
            ep_scores.extend(rows)

            if progress_bar:
                t.set_description(f"Running Average Loss: {avg_loss:.4f}")
            if use_wandb:
                wandb_steps = log_step_to_wandb(loss_value, avg_loss, float(np.nanmean(dmeans)), wandb_steps)

            # Optional evaluation artifacts, still computed one sample at a time.
            if recorder:
                if batch_size != 1:
                    raise ValueError(f"eval=True requires batch size 1, got {batch_size}.")
                sample = SampleRecord(nsids[0], spacings[0], vis_t[0], target_coords[0],
                                      pred_coords[0], rows[0])
                recorder.update(ind, sample, outputs, targets)

            if ind % GC_EVERY == 0:
                gc.collect()

    if recorder:
        recorder.finalize()

    avg_loss = running_loss / max(n_samples, 1)
    return avg_loss, wandb_steps, pd.DataFrame.from_records(ep_scores)
