import os
import warnings
import ast 
import nrrd
import numpy as np
import pandas as pd
import torch
import torchio as tio
from torch.utils.data import Dataset, DataLoader
from functools import partial 

# The test loader always yields one sample at a time (eval=True needs it).
TEST_BATCH_SIZE = 1


def extract_image(filename, index_order='F'):
    """Extract the image into a 3D numpy array [x, y, z] or [z, y, x]. 
    Args:
      filename: Path and name of nifti file.

    Returns:
      data: A 3D numpy array [x, y, z]
      header: An OrderedDict
    """

    data, header = nrrd.read(filename, index_order=index_order)
    if len(data.shape) == 4:
        data=data[:, :, :, 0]

    return data, header

def create_gaussian_heatmap(coord, template, alpha = 3, eps=1e-6, clip=False, mask=False):

    """
    Compute the heatmap value based on the Euclidean distance from a landmark.

    The kernel is exp(-d / (2 * alpha**2)), with d the unsquared Euclidean distance in voxels.
    This is the formula used in the paper and in all reported results.

    Args:
    coord : array-like
        Landmark coordinates, i.e., the center of the kernel.
    template : np.ndarray volume that corresponds to this gaussian heatmap. 
    alpha : float
        Coefficient controlling the spread of the kernel. If 0, a delta function is created.
    eps : float
        Threshold below which heatmap values are set to zero to avoid very small values.

    Returns:
    heatmap : a 3D matrix same shape as _template.shape_
        Heatmap value at pixel x relative to the landmark.
    """
    # Convert from torch to numpy array.
    # coord = coord.numpy()
    # Unpack the input dimensions
    D, H, W = template.shape
    # Create a grid of all possible (d, h, w) pixel coordinates
    # d_range: [0, 1, ..., D-1]
    # h_range: [0, 1, ..., H-1]
    # w_range: [0, 1, ..., W-1]
    d_range = torch.arange(D)
    h_range = torch.arange(H)
    w_range = torch.arange(W)
    
    # Use np.meshgrid to create a coordinate grid for the entire heatmap
    # d_grid, h_grid, w_grid each have shape (D, H, W) and represent all possible coordinates in 3D space
    d_grid, h_grid, w_grid = torch.meshgrid(d_range, h_range, w_range, indexing='ij')
    # Calculate the Euclidean distance (square root of the summed squares, so not squared) for every coordinate in the grid relative to the landmark
    distance = torch.sqrt((d_grid - coord[0])**2 + (h_grid - coord[1])**2 + (w_grid - coord[2])**2)

    heatmap = torch.zeros_like(template, dtype=float)    
    if alpha == 0:
        heatmap[int(coord[0]), int(coord[1]), int(coord[2])] = 1.0

    elif alpha < 0: 
        raise ValueError("Alpha must be non-negative.")

    else:
        # Exponential kernel on the unsquared distance, as in the paper.
        heatmap = torch.exp(-distance / (2 * alpha**2)) 
        # {!} Clip very low values. 
        # {?} 0 values might produce underflowing in softmax CE and may not be desirable. We want high penalties in the zero-information area!
        if clip:
            heatmap[heatmap < eps] = 0
        if mask:
            # Find indices where `template` is 0 and set corresponding heatmap values to 0
            heatmap[template == 0] = 0

    return heatmap, distance


class MyDataset(Dataset):
    """
    Custom dataset class for handling 3D NIfTI images and their ground truth (GT) heatmaps.
    """

    def __init__(self, dataset_dataframe_placeholder=None):
        pass
