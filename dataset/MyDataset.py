import ast
import os
import warnings

import nrrd
import numpy as np
import pandas as pd
import torch
import torchio as tio
from torch.utils.data import Dataset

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

def parse_visibles_cell(value):
    """
    Helper for parse_visibles_column: turn one visibles cell into a list of landmark names.

    A list saved to CSV is read back as text such as "['prn', 'enL']", so strings are parsed
    with ast.literal_eval. Testing `lmk in value` on the raw string would be a substring test.
    """
    if isinstance(value, (list, tuple, set)):
        return list(value)
    if isinstance(value, str):
        return list(ast.literal_eval(value))
    raise TypeError(f"Unsupported visibles value: {value!r}")

def parse_visibles_column(dataframe):
    """Parse the visibles column of a dataframe into a list of lists, one list per row."""
    return [parse_visibles_cell(value) for value in dataframe['visibles']]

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

    def __init__(self, dataframe, root, target_params, lmks, index_order='F', transformations=None):
        """
        Initializes the MyDataset class for loading and processing 3D medical imaging data.

        Args:
            dataframe (pd.DataFrame): A pandas DataFrame containing metadata for the scans, 
            such as file paths and associated labels.
            root (str): The root directory where the image files and landmark files are stored.
            'gaussian' and 'distance' for generating heatmaps or similar targets.
            target_params (tuple): A tuple containing parameters (alpha, eps) used for generating 
            the target outputs. 'alpha' controls the spread of the target distribution, 
            and 'eps' is a small value for numerical stability.
            lmk (str): The type or name of the landmark to extract from the data 
            (e.g., anatomical points).
            transformations (callable, optional): A callable object or function to apply data 
            augmentations or preprocessing on the input volumes and masks. Defaults to None.
            return_dist_m (bool, optional): If True, the dataset will also return the distance map 
            along with the processed data. Defaults to False.
        """
        # Validate inputs
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")
        if not os.path.isdir(root):
            raise ValueError(f"Root directory '{root}' does not exist.")
        if not isinstance(target_params, tuple) or len(target_params) != 4:
            raise ValueError("target_params must be a tuple of length 4 (alpha, eps, mask, clip).")
        if not isinstance(lmks, list) or not all(isinstance(lmk, str) for lmk in lmks):
            raise TypeError("lmk must be a list of strings.")
        if transformations is not None and not callable(transformations):
            raise TypeError("transformations must be callable or None.")
        if index_order not in ['F', 'C']:
            raise TypeError("index order must be F or C.")
        
        self.dataframe = dataframe
        self.root = root
        self.alpha, self.eps, self.mask, self.clip = target_params
        self.lmks = lmks
        self.transformations = transformations
        self.index_order = index_order
        # Parsed once, one list of visible landmark names per row (same order as the dataframe rows).
        self.visibles_lists = parse_visibles_column(dataframe)

    def __len__(self): 
        """Returns the number of 3D volumes in the dataset."""
        return len(self.dataframe)

    def __str__(self): 
        """
        Created by Yusuf B. Tanrıverdi, 2025 @ Pompeu Fabra University (UPF).

        If Karl Marx were here, he'd probably say:
        'The dataset is the opium of the programmer.'
        """
        return str(len(self.dataframe))
    
    def __getitem__(self, idx):
        """
        Retrieves a single 3D volume and its corresponding ground truth mask at the given index.

        Args:
            idx (int): Index of the volume to retrieve.

        Returns:
            tio.Subject: TorchIO Subject containing the image, target, and metadata.
        """
        # Load the 3D volume from the specified path
        image_path = os.path.join(self.root, self.dataframe.loc[idx, 'mscan'])
        volume, header = extract_image(image_path, self.index_order)
        volume = torch.from_numpy(volume)
        image_tensor = volume.unsqueeze(0)  # Add channel dimension (C, H, W, D)

        # Load the landmark file containing coordinates
        landmark_path = os.path.join(self.root, self.dataframe.loc[idx, 'mcsv'])
        landmark_df = pd.read_csv(landmark_path)

        target = torch.zeros((len(self.lmks), 2, *volume.shape), dtype=torch.float32)  # Initialize target tensor
        coord_tensor = torch.zeros((len(self.lmks), 3), dtype=torch.float32)  # Initialize coordinates tensor
        try:
            spacings = header.get('spacings')[:3]
        except TypeError as _:
            spacings = np.array([header['space directions'][0, 0], 
                          header['space directions'][1, 1], 
                          header['space directions'][2, 2]])
        # Create a visibility mask
        vis_t = torch.ones((len(self.lmks),))            
        # Extract the coordinates for the specified landmark
        for i, lmk in enumerate(self.lmks):
            if lmk not in landmark_df['label'].values:
                raise ValueError(f"Landmark '{lmk}' not found in {landmark_path}")
            landmark_row = landmark_df[landmark_df['label'] == lmk]
           
            if landmark_row.empty:
                raise ValueError(f"Landmark '{lmk}' not found in {landmark_path}")

            # Convert landmark coordinates to a tensor and adjust for pixel spacing
            coord = landmark_row[['x', 'y', 'z']].iloc[0].tolist()
            coord = coord / spacings  # Normalize by pixel spacings
            coord = torch.tensor(coord, dtype=torch.float32)
            coord_tensor[i] = coord  # Store the coordinates in the tensor
            # Coords are in voxel coordinates, now. 
            heatmap, distance = create_gaussian_heatmap(
                        coord, volume, alpha=self.alpha, eps=self.eps, clip=self.clip, mask=self.mask
                )  # Add dimension e.g, L, T, D, H, W
            
            target[i][0], target[i][1] = heatmap, distance  # Assign the generated target to the corresponding landmark index
            # List membership on the parsed visibles, not a substring test on the raw string.
            if lmk not in self.visibles_lists[idx]:
                vis_t[i] = 0 
        # Ensure transformations are provided
        if self.transformations is None:
            raise ValueError("Transformations are required but not provided.")
        # Apply transformations and create a TorchIO Subject
        subject = tio.Subject(
            image=self.transformations(tio.ScalarImage(tensor=image_tensor)),  # Apply transformations to the image
            target=target,  # Target heatmap and/or distance map
            name=self.dataframe.loc[idx, 'nsid'],  # Metadata: full ID of the subject
            pid=self.dataframe.loc[idx, 'npid'],  # Metadata: patient ID
            spacings=spacings,  # Pixel spacings
            coords = coord_tensor,  # Coordinates of landmarks
            lmk=self.lmks,  # List of landmarks
            visibles=self.dataframe.loc[idx, 'visibles'],  # Visibility flag list for landmarks, kept as the raw cell for the other scripts.
            vis_t=vis_t, # List of visible landmarks categorical to numerical (ordered by input targets)
            week=self.dataframe.loc[idx, 'week'],  # Metadata: patient ID
        )

        return subject

def get_train_val_dl(splitted_dataframe, params, transformations, val_batch_size=None):
    """
    Create training and validation DataLoaders from a pre-split dataframe.

    This function uses the provided split dataframe to generate `MyDataset` instances
    for training and validation. It then wraps them with `torchio.SubjectsLoader`
    to return ready-to-use DataLoaders.

    Args:
        splitted_dataframe (pd.DataFrame): DataFrame containing the full dataset with 
            a 'set' column:
                - 0: training samples
                - 1: validation samples
        params (Namespace): Configuration object with the following attributes:
            - sys (str): Base system path.
            - root (str): Dataset root folder.
            - generate (bool): Whether to generate additional features or labels.
            - alpha (float): Parameter passed to dataset.
            - eps (float): Parameter passed to dataset.
            - lmks (Any): Landmark information used in data loading.
            - training.batch_size (int): Batch size for training DataLoader.
            - validation.batch_size (int): Batch size for validation DataLoader.
            - training.num_workers (int): Number of subprocesses used for data loading.
        transformations (Callable): A set of data transformations to apply to each sample.
        val_batch_size (int, optional): Overrides validation.batch_size. Use TEST_BATCH_SIZE
            when the validation set stands in for a missing test set.

    Returns:
        tuple:
            - train_dl (tio.SubjectsLoader): DataLoader for training data.
            - val_dl (tio.SubjectsLoader): DataLoader for validation data.
    """

    if val_batch_size is None:
        val_batch_size = params.validation.batch_size

    g_cpu = torch.Generator()  # Create a generator for CUDA
    g_cpu.manual_seed(params.repro.generator_seed)  # Set the seed for reproducibility

    # Create training and validation datasets
    train_ds = MyDataset(
        splitted_dataframe[splitted_dataframe['set'] == 0].reset_index(drop=True), # Subset for training
        params.ds.sys + params.ds.root,                     # Root directory
        (params.gh.alpha, params.gh.eps, params.gh.clip, params.gh.mask),                  # Additional parameters
        params.lmks,                                          # Landmark information
        params.ds.index_order,
        transformations,                              # Preprocessing transformations

    )
    val_ds = MyDataset(
        splitted_dataframe[splitted_dataframe['set'] == 1].reset_index(drop=True),   # Subset for validation
        params.ds.sys + params.ds.root,                     # Root directory
        (params.gh.alpha, params.gh.eps, params.gh.clip, params.gh.mask),                  # Additional parameters
        params.lmks,                                          # Landmark information        
        params.ds.index_order,
        transformations,                              # Preprocessing transformations
    )

    if len(train_ds) != 0:
        # Create DataLoaders for training and validation datasets
        train_dl = tio.SubjectsLoader(
            dataset=train_ds,
            batch_size=params.training.batch_size,  # Batch size for training
            shuffle=True,                        # Shuffle training data
            num_workers=params.training.num_workers,      # Number of worker threads
            generator=g_cpu,                        # Use the generator for reproducibility
        )
    else:
        warnings.warn("No train dataset found. Please be aware. Returning none.")
        train_dl = None

    if len(val_ds) != 0:
        val_dl = tio.SubjectsLoader(
            dataset=val_ds,
            batch_size=val_batch_size,          # Batch size for validation
            shuffle=False,                      # Do not shuffle validation data
            num_workers=0      # Number of worker threads
        )
    else:
        warnings.warn("No validation dataset found. Please be aware. Returning none.")
        val_dl = None

    return train_dl, val_dl


def get_test_dl(splitted_dataframe, params, transformations):
    """
    Create a DataLoader for the test set using the provided parameters and transformations.

    This function filters the input dataframe for test entries (where 'set' == 2),
    initializes a dataset, and wraps it in a PyTorch-Ignite DataLoader for batch inference.

    Args:
        splitted_dataframe (pd.DataFrame): The full dataframe with a 'set' column where:
                                           0 = train, 1 = val, 2 = test.
        params (Namespace or dict-like): Configuration object containing:
            - sys (str): System root path prefix.
            - root (str): Relative dataset root path.
            - generate (bool): Whether to use synthetic/generated data.
            - alpha (float): Hyperparameter passed to the dataset.
            - eps (float): Another dataset hyperparameter.
            - lmks (list): List of landmark names.
            - num_workers (int): Number of worker threads for data loading.
        transformations (Callable): Transformations to apply to each sample (e.g., augmentation, normalization).

    Returns:
        torch.utils.data.DataLoader: DataLoader instance for the test set, ready for evaluation/inference.
    """

    # Create test dataset
    test_ds = MyDataset(
        splitted_dataframe[splitted_dataframe['set'] == 2].reset_index(drop=True), # Subset for test
        params.ds.sys + params.ds.root,                    # Root directory
        (params.gh.alpha, params.gh.eps, params.gh.clip, params.gh.mask),                  # Additional parameters
        params.lmks,                                        # Landmark information
        params.ds.index_order,
        transformations,                             # Preprocessing transformations

    )

    # Create DataLoader for the test dataset
    if len(test_ds) != 0:
        test_dl = tio.SubjectsLoader(
            dataset=test_ds,
            batch_size=TEST_BATCH_SIZE,         # Always one sample at a time
            shuffle=False,                      # Do not shuffle test data
            num_workers=1,      # Number of worker threads
        )
    else:
        warnings.warn("No test dataset found. Please be aware. Returning none.")
        test_dl = None

    return test_dl


def get_eval_dl(splitted_dataframe, params, transformations):
    """
    Create a batch size 1 DataLoader for evaluation, falling back to the validation set.

    Args:
        splitted_dataframe (pd.DataFrame): Dataframe with a 'set' column (0 train, 1 val, 2 test).
        params (Namespace): Configuration object.
        transformations (Callable): Transformations to apply to each sample.

    Returns:
        torch.utils.data.DataLoader: Test loader, or validation loader if the test set is empty.

    Raises:
        ValueError: If both the test and the validation sets are empty.
    """
    test_dl = get_test_dl(splitted_dataframe, params, transformations)
    if test_dl is not None:
        return test_dl
    _, val_dl = get_train_val_dl(splitted_dataframe, params, transformations, val_batch_size=TEST_BATCH_SIZE)
    if val_dl is None:
        raise ValueError("Neither a test nor a validation subset was found in the dataframe.")
    warnings.warn("No test subset found, the validation subset is used for evaluation.")
    return val_dl
