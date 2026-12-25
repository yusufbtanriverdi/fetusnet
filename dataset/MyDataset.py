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

    def __init__(self, dataframe, root, target_params, lmks, index_order='F', transformations=None):
        """
        Initializes the MyDataset class for loading and processing 3D medical imaging data.

        Args:
            dataframe (pd.DataFrame): A pandas DataFrame containing metadata for the scans, 
            such as file paths and associated labels.
            root (str): The root directory where the image files and landmark files are stored.
            'gaussian' and 'distance' for generating heatmaps or similar targets.
            target_params (tuple): A tuple containing parameters (alpha, eps, clip, mask) used for generating 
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
            raise ValueError("target_params must be a tuple of length 4 (alpha, eps, clip, mask).")
        if not isinstance(lmks, list) or not all(isinstance(lmk, str) for lmk in lmks):
            raise TypeError("lmk must be a list of strings.")
        if transformations is not None and not callable(transformations):
            raise TypeError("transformations must be callable or None.")
        if index_order not in ['F', 'C']:
            raise TypeError("index order must be F or C.")

        dataframe['vis_str_arr'] = dataframe['visibles'].apply(ast.literal_eval)
        self.dataframe = dataframe
        self.root = root
        # Same order as the callers pass: (gh.alpha, gh.eps, gh.clip, gh.mask).
        self.alpha, self.eps, self.clip, self.mask = target_params
        self.lmks = lmks
        self.transformations = transformations
        self.index_order = index_order

    def get_spacings(self, header):
        """Helper for get_metadata: voxel spacings (3,) from an NRRD header."""
        try:
            return header.get('spacings')[:3]
        except TypeError:
            return np.array([header['space directions'][i, i] for i in range(3)])

    def get_coords(self, landmark_df, landmark_path, spacings):
        """Helper for get_metadata: landmark coordinates in voxels, shape (L, 3), ordered like self.lmks."""
        missing = set(self.lmks) - set(landmark_df['label'].values)
        if missing:
            raise ValueError(f"Landmarks {sorted(missing)} not found in {landmark_path}")
        # Same as iloc[0] before: the first row of each label is used.
        first_rows = landmark_df.drop_duplicates('label').set_index('label')
        coords = first_rows.loc[self.lmks, ['x', 'y', 'z']].to_numpy() / spacings
        return torch.tensor(coords, dtype=torch.float32)

    def get_vis_t(self, idx):
        """Helper for get_metadata: visibility target (L,), 1 if the landmark is in the visible list."""
        visibles = self.dataframe.loc[idx, 'vis_str_arr']
        return torch.tensor([float(lmk in visibles) for lmk in self.lmks], dtype=torch.float32)

    def get_metadata(self, idx):
        """
        Light version of __getitem__: the metadata of one scan, without voxels and heatmaps.

        Args:
            idx (int): Index of the volume.

        Returns:
            dict: name, pid, week, spacings, coords (L, 3), lmk, visibles and vis_t (L,).
        """
        # Load the 3D volume's header from the specified path
        image_path = os.path.join(self.root, self.dataframe.loc[idx, 'mscan'])
        header = nrrd.read_header(image_path)
        spacings = self.get_spacings(header)
        
        # Load the landmark file containing coordinates
        landmark_path = os.path.join(self.root, self.dataframe.loc[idx, 'mcsv'])
        landmark_df = pd.read_csv(landmark_path)
        # Get target coordinates
        coord_tensor = self.get_coords(landmark_df, landmark_path, spacings)

        return {
            'name': self.dataframe.loc[idx, 'nsid'],
            'pid': self.dataframe.loc[idx, 'npid'],
            'week': self.dataframe.loc[idx, 'week'],
            'spacings': spacings,
            'coords': coord_tensor,
            'lmk': self.lmks,
            'visibles': self.dataframe.loc[idx, 'vis_str_arr'],
            'vis_t': self.get_vis_t(idx),         # Create a visibility mask
        }

    def get_metadata_frame(self, idx):
        """Helper for inspection: get_metadata as a one-row dataframe."""
        return pd.DataFrame([self.get_metadata(idx)])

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
        spacings = self.get_spacings(header)

        # Load the landmark file containing coordinates
        landmark_path = os.path.join(self.root, self.dataframe.loc[idx, 'mcsv'])
        landmark_df = pd.read_csv(landmark_path)

        target = torch.zeros((len(self.lmks), 2, *volume.shape), dtype=torch.float32)  # Initialize target tensor
        # Get target coordinates
        coord_tensor = self.get_coords(landmark_df, landmark_path, spacings)
        # Create a visibility mask
        vis_t = self.get_vis_t(idx)
        for i in range(len(self.lmks)):
            # Coords are in voxel coordinates, now. 
            heatmap, distance = create_gaussian_heatmap(
                        coord_tensor[i], volume, alpha=self.alpha, eps=self.eps, clip=self.clip, mask=self.mask
                )  # Add dimension e.g, L, T, D, H, W
            
            target[i, 0] = heatmap
            target[i, 1] = distance # Assign the generated target to the corresponding landmark index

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
            visibles=self.dataframe.loc[idx, 'vis_str_arr'],  # Visibility flag list for landmarks.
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

def collate_by_idx(indices, dataset):
    """Collate a batch of indices into metadata: tensors are stacked, the other keys stay lists."""
    items = [dataset.get_metadata(idx) for idx in indices]
    batch = {key: [item[key] for item in items] for key in items[0]}
    batch['vis_t'] = torch.stack(batch['vis_t'])
    batch['coords'] = torch.stack(batch['coords'])
    return batch


def get_idx_dl(dataset, batch_size=64, num_workers=0):
    """Helper for scripts: a DataLoader over range(len(dataset)) that calls dataset.get_metadata per index."""
    return DataLoader(
        list(range(len(dataset))), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=partial(collate_by_idx, dataset=dataset),
    )