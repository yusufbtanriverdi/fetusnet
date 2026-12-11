import datetime
import json
import logging
import os
from types import SimpleNamespace

import wandb
import yaml


def flatten_namespace_to_dict(ns, prefix=""):
    """Recursively flattens a namespace tree to help match keys against help.yaml."""
    flat = {}
    if isinstance(ns, SimpleNamespace):
        for k, v in ns.__dict__.items():
            new_prefix = f"{prefix}.{k}" if prefix else k
            flat.update(flatten_namespace_to_dict(v, new_prefix))
    else:
        flat[prefix] = ns
    return flat

def namespace_to_dict(ns):
    """
    Recursively converts a RecursiveNamespace (or SimpleNamespace) 
    back into a standard nested dictionary.
    """
    if isinstance(ns, SimpleNamespace):
        result = {}
        for key, value in ns.__dict__.items():
            result[key] = namespace_to_dict(value)
        return result
    elif isinstance(ns, list):
        return [namespace_to_dict(item) for item in ns]
    else:
        return ns


def read_saved_lmks(experiment_dir):
    """
    Read the landmark list that an experiment was trained with.

    Supports the new top-level `lmks` key and the old `target: lmks:` layout.

    Args:
        experiment_dir (str): Experiment directory that contains params.yaml.

    Returns:
        list or None: Saved landmark names, or None if params.yaml or the key is missing.
    """
    params_path = os.path.join(experiment_dir, 'params.yaml')
    if not os.path.exists(params_path):
        return None
    with open(params_path, 'r') as f:
        saved = yaml.safe_load(f) or {}
    if 'lmks' in saved:
        return saved['lmks']
    return (saved.get('target') or {}).get('lmks')


def check_lmks_match_checkpoint(lmks, experiment_dir):
    """
    Make sure the current landmark order equals the one used for training.

    Output channel i of the model is landmark i of the training list, so a different
    order silently scores every channel against the wrong landmark.

    Args:
        lmks (list): Landmark names in the current config.
        experiment_dir (str): Experiment directory of the checkpoint.

    Raises:
        ValueError: If the saved list differs from the current one, in content or order.
    """
    saved_lmks = read_saved_lmks(experiment_dir)
    if saved_lmks is None:
        logging.getLogger(__name__).warning(
            f"No saved landmark list found in {experiment_dir}/params.yaml. "
            "Cannot verify that the landmark order matches training."
        )
        return
    if list(saved_lmks) != list(lmks):
        mismatches = [(i, a, b) for i, (a, b) in enumerate(zip(saved_lmks, lmks)) if a != b]
        raise ValueError(
            "Landmark list differs from the one used for training "
            f"({experiment_dir}/params.yaml).\n"
            f"  trained with: {list(saved_lmks)}\n"
            f"  current:      {list(lmks)}\n"
            f"  first differences (index, trained, current): {mismatches[:5]}\n"
            "Fix `lmks` in config/default.yaml or pass --lmks=[...] in the trained order."
        )


def create_experiment_id(prefix, create_directory=True):
    """
    Creates a unique experiment directory under runs/YYYY-MM-DD/, named as prefix + counter suffix.
    
    Args:
        prefix: Experiment base name.
        create_directory (bool): If True, creates the directory.
    
    Returns:
        tuple:
            - experiment_directory (str or None): Full path like 'runs/YYYY-MM-DD/prefix_counter'
            - experiment_id (str): Unique experiment name like 'prefix' or 'prefix_1', 'prefix_2', etc.
    """

    current_time = datetime.datetime.now()
    date_str = current_time.strftime("%Y-%m-%d")
    base_dir = os.path.join("runs", date_str)
    os.makedirs(base_dir, exist_ok=True)

    base_experiment_name = prefix
    experiment_name = base_experiment_name
    experiment_dir = os.path.join(base_dir, experiment_name)
    counter = 1

    while os.path.exists(experiment_dir):
        experiment_name = f"{base_experiment_name}_{counter}"
        experiment_dir = os.path.join(base_dir, experiment_name)
        counter += 1

    if create_directory:
        os.makedirs(experiment_dir, exist_ok=False)

    return experiment_dir, experiment_name

def save_experiment_parameters(experiment_directory, experiment_id, params, date):
    """
    Saves experiment parameters and metadata as a JSON file inside the experiment directory.

    Args:
        experiment_directory (str): Path to the experiment directory where the log will be saved.
        experiment_id (str): Unique experiment identifier.
        params (object or dict): Parameters to log. Can be a Namespace, object with __dict__, or dict.
        date (str): Date string of the experiment (e.g., '2025-07-03').
    """

    # Ensure the experiment directory exists
    if not os.path.exists(experiment_directory):
        os.makedirs(experiment_directory, exist_ok=True)

    log_file = os.path.join(experiment_directory, "parameters.json")

    # Convert params to dictionary safely
    if hasattr(params, '__dict__'):
        params_dict = vars(params)
    elif isinstance(params, dict):
        params_dict = params
    else:
        # Try to convert any other object with attributes
        params_dict = {k: getattr(params, k) for k in dir(params) if not k.startswith('_') and not callable(getattr(params, k))}

    # Add experiment ID and date into the log data
    log_data = {
        "Experiment_ID": experiment_id,
        "Date": date,
        "Parameters": params_dict
    }

    # Write to JSON file with indentation for readability
    with open(log_file, "w") as log:
        json.dump(log_data, log, indent=4)

def log_epoch_to_wandb(train_loss, val_loss, ep_scores, global_wandb_steps):
    """
    Logs training and validation losses along with landmark-specific metrics to Weights & Biases (wandb).

    Args:
        train_loss (float): Training loss for the current epoch.
        val_loss (float): Validation loss for the current epoch.
        ep_scores (dict): Dictionary containing evaluation metrics (e.g., dmean per landmark).
        params: Configuration object containing:
            - use_wandb (bool): Flag to enable wandb logging.
            - lmks (list): List of landmark identifiers.
        global_wandb_steps (dict): Dictionary tracking global step counters (e.g., {'epoch': int}).
    """
    # Log generic losses
    wandb.log({'epoc/val_loss': val_loss, 'epoc/epoch': global_wandb_steps['epoch']})
    wandb.log({'epoc/train_loss': train_loss, 'epoc/epoch': global_wandb_steps['epoch']})
    wandb.log({'epoc/dmean': ep_scores['dmean'].mean(), 'epoc/epoch': global_wandb_steps['epoch']})

    # Log per-landmark evaluation metrics
    # for lmk in params.lmks:
    #     metric_name = f'dmean_{lmk}'
    #     if metric_name in ep_scores:
    #         wandb.log({f'epoc/{metric_name}': ep_scores[metric_name].mean(),
    #                    'epoc/epoch': global_wandb_steps['epoch']})

    # Increment epoch counter
    global_wandb_steps['epoch'] += 1
    return global_wandb_steps

def get_unused_path(path):
    """
    Return path, or path with a counter suffix before the extension if it already exists.

    Args:
        path (str): Desired file path, e.g. 'dir/test_scores.csv'.

    Returns:
        str: A path that does not exist yet, e.g. 'dir/test_scores_1.csv'.
    """
    root, extension = os.path.splitext(path)
    candidate = path
    counter = 1
    while os.path.exists(candidate):
        candidate = f"{root}_{counter}{extension}"
        counter += 1
    return candidate

def save_test_scores(test_scores, experiment_dir):
    """
    Save per-sample test scores and their mean over samples, never overwriting earlier files.

    Args:
        test_scores (pd.DataFrame): One row per sample, with an 'nsid' column.
        experiment_dir (str): Directory of the experiment.

    Returns:
        tuple: Paths of the scores file and of the mean scores file.
    """
    scores_path = get_unused_path(os.path.join(experiment_dir, "test_scores.csv"))
    mean_path = get_unused_path(os.path.join(experiment_dir, "test_scores_mean.csv"))
    test_scores.to_csv(scores_path, index=False)
    test_scores.drop(['nsid'], axis=1).mean().to_csv(mean_path)
    return scores_path, mean_path

def update_dataframe(dataframe, params):
    # Construct full file paths by joining base paths with relative paths
    paths = dataframe['mscan'].apply(lambda x: os.path.join(params.ds.sys + params.ds.root, x))

    # Create a boolean mask for existing files
    mask = paths.apply(os.path.exists)

    # Filter DataFrame by mask and reset index
    dataframe = dataframe[mask].reset_index(drop=True)
    
    # Clear nonfrontal
    # dataframe = dataframe[~dataframe['nonfrontal_after_rot']].reset_index(drop=True)
    # Clear set = -1 
    # dataframe = dataframe[dataframe['set'] != -1].reset_index(drop=True)
    
    return dataframe

def test_loaders(dataloader):
    from tqdm import tqdm
    """
    Test function to validate the DataLoader functionality.

    This function iterates through the provided DataLoader, printing out the shapes
    of the input volumes and target heatmaps for each batch. It serves as a basic
    sanity check to ensure that the DataLoader is correctly loading and batching data.

    Args:
        dataloader (torch.utils.data.DataLoader): The DataLoader instance to be tested.

    Returns:
        None
    """
    for _ in tqdm(dataloader):
        pass
