import datetime
import os
import random
import sys
import warnings
from pprint import pformat

import numpy as np
import pandas as pd
import torch
import torchio as tio
import wandb
import yaml

from config.parser import setup_config
from config.wandb import initialize_wandb
from dataset.MyDataset import MyDataset, get_eval_dl, get_idx_dl, get_test_dl, get_train_val_dl
from dataset.preprocess import preprocess_loop
from dataset.statistics.prepare import prepare
from dataset.statistics.split import crossfold_split
from logger_setup import setup_logger
from net.model.utility.checkpoints import (
    load_checkpoint,
    resume_training,
    save_checkpoint,
)
from net.model.utility.get_fresh_model import get_fresh_model
from net.phases.infer import infer_one_ep
from net.phases.train import train_one_ep
from net.plot.volumes import plot_3d, start_game_3d
from scripts.script_concept_fig import create_disc_figure
from scripts.script_generate_targets import generate
from scripts.script_mean_template import plot_mean_volume
from scripts.script_spatial_prior import plot_spatial_prior
from scripts.script_visibility_rate_fig import create_visibility_rate_plot
from scripts.script_weeks_fig import create_weeks_plot
from utils import (
    check_lmks_match_checkpoint,
    create_experiment_id,
    log_epoch_to_wandb,
    namespace_to_dict,
    save_test_scores,
    test_loaders,
    update_dataframe,
)

# Subsets that script_visibility_rate can use, with their 'set' values. 'all' is train, val and test together.
VISIBILITY_SUBSETS = {'train': [0], 'val': [1], 'test': [2], 'all': [0, 1, 2]}


def has_test_3dfetus_column(scans_df):
    """Helper for apply_test_3dfetus_split: True if the dataframe has the 3DFetus test list column."""
    return "test_3DFetus" in scans_df.columns


def apply_test_3dfetus_split(scans_df, enabled):
    """
    Mark the scans of the 3DFetus test list as test (set=2).

    A: the flag split.test3dFetus is on. B: the dataframe has the test_3DFetus column.
    - A and B: rows with test_3DFetus true get set=2, the other rows keep their set value.
    - A and not B: fail with a clear message.
    - Otherwise: the dataframe is left as it is.
    """
    has_column = has_test_3dfetus_column(scans_df)
    if enabled and not has_column:
        raise KeyError("split.test3dFetus is true but the dataframe has no test_3DFetus column.")
    if enabled and has_column:
        scans_df.loc[scans_df["test_3DFetus"].astype(bool), "set"] = 2
    return scans_df


def build_subset_dataset(scans_df, params, set_value):
    """
    Helper for select_subset_loaders: the dataset of one subset, without transformations since no image is read.

    Returns:
        MyDataset or None: None if the subset has no scans.
    """
    subset_df = scans_df[scans_df['set'] == set_value].reset_index(drop=True)
    if len(subset_df) == 0:
        return None
    return MyDataset(
        subset_df,
        params.ds.sys + params.ds.root,
        (params.gh.alpha, params.gh.eps, params.gh.clip, params.gh.mask),
        params.lmks,
        params.ds.index_order,
        None,
    )


def drop_missing_datasets(datasets):
    """Helper for select_subset_loaders: keep the datasets that exist (an empty subset gives None)."""
    return [dataset for dataset in datasets if dataset is not None]


def select_subset_loaders(scans_df, params, subset):
    """
    Create the light metadata loaders that cover the requested subset.

    Each loader runs over the indices of its dataset and calls get_metadata, so no volume and no heatmap is built.

    Args:
        subset (str): One of 'train', 'val', 'test', 'all'.

    Returns:
        list: One or more dataloaders that yield get_metadata batches.
    """
    if subset not in VISIBILITY_SUBSETS:
        raise ValueError(f"script.visibility_rate.subset must be one of {list(VISIBILITY_SUBSETS)}, got '{subset}'.")
    datasets = [build_subset_dataset(scans_df, params, set_value) for set_value in VISIBILITY_SUBSETS[subset]]
    datasets = drop_missing_datasets(datasets)
    if len(datasets) == 0:
        raise ValueError(f"No scans found for the subset '{subset}'.")
    return [get_idx_dl(dataset) for dataset in datasets]


def pipe(dataframe, experiment_dir, params, transformations, global_wandb_steps, training_state, validate=True):
    """
    Train and validate from training_state, which is fresh or restored from a checkpoint.

    Args:
        training_state (dict): model, criteria, optimizer, multi_noise_loss, best_val_loss, start_epoch.

    Returns:
        tuple: Train and validation losses of the epochs trained in this call.
    """
    train_dl, val_dl = get_train_val_dl(dataframe, params, transformations=transformations)
    # Without a validation subset, validate on the test subset.
    if val_dl is None: val_dl = get_test_dl(dataframe, params, transformations=transformations)
    if val_dl is None: raise ValueError("Neither a validation nor a test subset was found.")
    logger.info(f"Training - validation subset sizes: {len(train_dl.dataset), len(val_dl.dataset)}")
    model, criteria, optimizer, multi_noise_loss, best_val_loss, start_epoch = (
        training_state[key] for key in
        ['model', 'criteria', 'optimizer', 'multi_noise_loss', 'best_val_loss', 'start_epoch']
    )
    if start_epoch >= params.training.epochs:
        raise ValueError(f"Nothing to train, resuming at epoch {start_epoch} of {params.training.epochs}.")
    logger.info(optimizer)
    for criterion in criteria:
        logger.info(criterion)

    train_losses = []
    val_losses = []
    val_loss = torch.inf
    # Epoch training loop
    for epoch in range(start_epoch, params.training.epochs):
        logger.info(f" \n[Epoch {epoch + 1}/{params.training.epochs}] \n ")

        # Train for one epoch
        train_loss, global_wandb_steps = train_one_ep(
            model, 
            train_dl, 
            criteria, 
            multi_noise_loss if params.training.mnl else None,
            optimizer, 
            params.device, 
            global_wandb_steps,
            params.wandb.log,
            progress_bar=params.training.progress_bar
        )

        if validate:
            val_loss, global_wandb_steps, ep_scores = infer_one_ep(
                model, 
                val_dl, 
                criteria, 
                multi_noise_loss if params.training.mnl else None,
                params.device,
                global_wandb_steps, 
                params.wandb.log,
                lmks = params.lmks,
                experiment_dir=experiment_dir,
                eval=False, 
                **namespace_to_dict(params.validation)
            )
        
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, optimizer, epoch, val_loss, 
                                os.path.join(experiment_dir, 'best.pt'))

        # Save last model
        save_checkpoint(model, optimizer, epoch, val_loss, 
                        os.path.join(experiment_dir, 'last.pt'))

        logger.info(f"Train loss: {train_loss}")
        logger.info(f"Validation loss: {val_loss}")
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if params.wandb.log:
            global_wandb_steps = log_epoch_to_wandb(train_loss, val_loss, ep_scores, global_wandb_steps)

    return train_losses, val_losses

print("Torch cuda is available? ", torch.cuda.is_available())
# Suppress UserWarnings
warnings.filterwarnings("ignore", category=UserWarning)
# Initialize parameters
# params = parameters_parsing()
params = setup_config()
# Apply reproducibility settings
# Set random seed from parameters for reproducibility
torch_seed = params.repro.model_seed
# Set environment variables for deterministic behavior
os.environ["PYTHONHASHSEED"] = str(torch_seed)  # Python hash randomization
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"  # CUDA determinism configuration
# Set PyTorch seeds for reproducibility across CPU and GPU
torch.manual_seed(torch_seed)  # CPU seed
torch.cuda.manual_seed(torch_seed)  # GPU seed (current device)
torch.cuda.manual_seed_all(torch_seed)  # All GPU devices
# Set NumPy and random module seeds
np.random.seed(torch_seed)  # NumPy random seed
random.seed(torch_seed)  # Python random module seed
# Enable deterministic algorithms in PyTorch
torch.backends.cudnn.deterministic = params.repro.deterministic  # Use deterministic CUDA algorithms
torch.backends.cudnn.benchmark = params.repro.benchmark  # Disable auto-tuning (slower but reproducible)
# torch.use_deterministic_algorithms(True)  # Force deterministic behavior globally

# Convert to dictionary (if Namespace or similar)
params_as_dict = namespace_to_dict(params)  # or: params.__dict__ if vars() doesn't work
if params.mode in ['test', 'interactive_plot', 'interactive_game'] or params.resume:
    experiment_dir = params.checkpoint
    # Channel i of the model is landmark i of training, so the order must match.
    check_lmks_match_checkpoint(params.lmks, experiment_dir)
else:
    experiment_dir, experiment_name = create_experiment_id(params.prefix)
    # Write to JSON
    with open(os.path.join(experiment_dir, 'params.yaml'), 'w') as f:
        yaml.dump(params_as_dict, f, indent=6)

stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
# save_experiment_parameters(experiment_dir, experiment_name, params, stamp)

# Initialize logger
logger = setup_logger(experiment_dir)
logger.info(f"Experiment directory created at: {experiment_dir}")
logger.info(f"Experiment started and parameters are saved. This is the experiment dir: {experiment_dir} ")
logger.info(f"System path set to: {params.ds.sys}")
logger.info(f"Device set to: {params.device}")
logger.info("Searching for  dataframe in system+dataset_root... \n If you did not prepare such dataframe or you think it misses some samples, please re-run this script in prepare mode and specify datasets")

if 'script' in params.mode:
    import seaborn as sns
    logger.info(f"Running a script mode: {params.mode}")

    sns.set_style(
        'whitegrid',
        {'font.family': 'sans-serif', 'font.sans-serif': 'Verdana'}
    )
    sns.set_theme(
        'paper',
        'whitegrid',
        font_scale=2,
        palette='husl'
    )

if params.mode == 'script_concept':
    logger.info("Running script_concept_fig.py")
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    create_disc_figure(params.script.save_dir, params.script.temp_dir, params.loss.w, **namespace_to_dict(params.script.concept))
    sys.exit()  # Exit after running the script to prevent further execution

if params.mode == 'prepare':
    main_dataframe_path = prepare(params) # Create info frames

# Load or create sinfo dataframe
main_dataframe_path = os.path.join(params.ds.sys, params.ds.root, params.ds.dataframe + '.csv')
if os.path.exists(main_dataframe_path):
    scans_df = pd.read_csv(main_dataframe_path)
else:
    logger.error(f"Main dataframe not found @ {main_dataframe_path}.")
    raise FileNotFoundError("Main dataframe not found.")

if params.mode == 'presplit':
    splitdataframe_path = crossfold_split(scans_df, params)

if params.mode == 'preprocess':
    ct = preprocess_loop(scans_df, 
                                       params.prepro.index_order, 
                                       params.ds.sys + params.prepro.save_dir, 
                                       params.prepro.filter_size,
                                       params.prepro.filter_mode,
                                       params.prepro.downsampling,
                                       params.prepro.desired_size,
                                       params.prepro.seed_val, 
                                       params.prepro.test_it,
                                       params.prepro.int_rad, 
                                       params.prepro.checkpoint_path, 
                                       params.device,
                                       mode=params.prepro.mode, filter=params.prepro.filter,
                                    )
    # Save the preprocessing summary alongside the generated outputs.
    log_path = os.path.join(params.ds.sys + params.prepro.save_dir, "preprocessing_summary.log")
    summary = "\n".join([
        f"ct: {ct}",
        f"ct_not_found: {len(scans_df)-ct}",
        "params:",
        pformat(params.prepro),
        "",
    ])
    with open(log_path, 'w') as f:
        f.write(summary)

if not "set" in list(scans_df.keys()):
    raise KeyError("Perhaps, you are using wrong dataframe!")

# Mark the 3DFetus test list as set=2 (see apply_test_3dfetus_split for the cases).
scans_df = apply_test_3dfetus_split(scans_df, params.split.test3dFetus)
if params.split.test3dFetus:
    logger.info(f"The scan(s) on the test list of 3DFetus are marked as test (set=2). Check the number of test samples in the next lines.")

logger.info(f"Main dataframe path: {main_dataframe_path}")
logger.info(f"Total number of input in  dataframe: {len(scans_df)}")
logger.info(f"Training - validation - test subset sizes: {len(scans_df[scans_df['set'] == 0]), len(scans_df[scans_df['set'] == 1]), len(scans_df[scans_df['set'] == 2])}")

if params.mode == 'script_weeks':
    logger.info("Running script_weeks_fig.py")
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    create_weeks_plot(params.script.save_dir, scans_df)
    sys.exit()  # Exit after running the script to prevent further execution

# Define transformations for 3D images
transforms = [
                tio.RescaleIntensity((0, 1)), 
                # tio.Flip(axes=('L',)),
              ] if params.training.rescale_inputs else []
transformations = tio.Compose(transforms)
logger.info("Transformations are created.")

if params.mode == 'test_loaders':
    logger.info("I have been asked to test loaders... Here it goes.")
    train_dl, val_dl = get_train_val_dl(scans_df, params, transformations=transformations)
    test_loaders(train_dl)
    test_loaders(val_dl)

logger.info(f"I am cleaning the dataframe from non-existing files and nonfrontal cases... {len(scans_df)}")
scans_df = update_dataframe(scans_df, params)
logger.info(f"After cleaning, total number of input in dataframe: {len(scans_df)}")
logger.info(f"!__[U]__! Training - validation - test subset sizes: {len(scans_df[scans_df['set'] == 0]), len(scans_df[scans_df['set'] == 1]), len(scans_df[scans_df['set'] == 2])}")

if params.mode in ['script_generate', 'interactive_plot', 'interactive_game']:
    logger.info("Running one of the interactive modes...")
    scans_df = scans_df.loc[scans_df['npid'].isin(params.test_patients)]
    if len(scans_df) == 0:
        raise KeyError("No test patient is given. Aborting mission...")
    if params.mode == 'interactive_plot':
        plot_3d(scans_df, experiment_dir, params)
    elif params.mode == 'script_generate':
        generate(scans_df, experiment_dir, params)
    elif params.mode == 'interactive_game':
        start_game_3d(scans_df, experiment_dir, params)

global_wandb_steps = {'train_loss': 0, 
                      'val_loss': 0, 
                      'epoch': 0}

if params.mode == 'train':
    logger.info("...... Training mode has started  .......")
    if params.wandb.log: initialize_wandb(params, experiment_name)
    # Initialize model, loss, optimizer
    model, criteria, optimizer, multi_noise_loss, best_val_loss = get_fresh_model(params)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    start_epoch = 0
    if params.resume:
        # Weights, optimizer state and the epoch counter come from last.pt of the experiment.
        model, optimizer, start_epoch, best_val_loss = resume_training(model, optimizer, experiment_dir)
        global_wandb_steps['epoch'] = start_epoch
        logger.info(f"Resuming training from epoch {start_epoch} with best validation loss {best_val_loss}.")
        logger.info(f"Resuming training from checkpoint loaded at {stamp}.")

    training_state = {
        'model': model, 'criteria': criteria, 'optimizer': optimizer,
        'multi_noise_loss': multi_noise_loss, 'best_val_loss': best_val_loss, 'start_epoch': start_epoch,
    }
    train_losses, val_losses = pipe(scans_df, experiment_dir, params, transformations, global_wandb_steps, training_state)
    # Combine losses into a DataFrame
    loss_df = pd.DataFrame({
        'epoch': start_epoch + np.arange(len(train_losses)),
        'train_loss': train_losses,
        'val_loss': val_losses
    })
    # Save to CSV or any preferred format
    loss_df.to_csv(os.path.join(experiment_dir, f"losses_{stamp}.csv"), index=False)

    model_dir = experiment_dir + '/' + params.validation.use_model + '.pt'
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"Model directory {model_dir} does not exist.")
    
    model, optimizer, epoch, best_val_loss = load_checkpoint(model, optimizer, model_dir) 
    logger.info(f"\n--- Testing {params.validation.use_model} model from {model_dir} --- \n")
        
    test_dl = get_eval_dl(scans_df, params, transformations=transformations)
    eval_dict = namespace_to_dict(params.validation)
    loss_dict = namespace_to_dict(params.loss)
    eval_dict['loss_params'] = loss_dict
    test_loss, global_wandb_steps, test_scores  = infer_one_ep(
                model, 
                test_dl, 
                criteria, 
                multi_noise_loss if params.training.mnl else None,
                params.device,
                global_wandb_steps, 
                params.wandb.log,
                lmks = params.lmks,
                experiment_dir=experiment_dir,
                eval=False, 
                **eval_dict
            )
    
    logger.info(f"Test loss: {test_loss}")
    logger.info(f"Test scores: \n {test_scores.drop(['nsid'], axis=1).mean()}")
    save_test_scores(test_scores, experiment_dir)

    if params.wandb.log: wandb.finish()

if params.mode == 'script_spatial_prior':
    logger.info("Running script_spatial_prior.py")
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if params.script.spatial_prior.validation:
        shape_dl = get_eval_dl(scans_df, params, transformations=transformations)
    else:
        shape_dl, _ = get_train_val_dl(scans_df, params, transformations=transformations)
    plot_spatial_prior(shape_dl, 
                    device=params.device, 
                    lmks=params.lmks, 
                    output_dir=params.script.save_dir,
                    temp_dir=params.script.temp_dir,
                    df_name=params.script.spatial_prior.df_name,
                    fig_name=params.script.spatial_prior.fig_name,
                    html_name=params.script.spatial_prior.html_name,
                    progress_bar=params.script.spatial_prior.progress_bar,
                    check_vis=params.validation.check_vis,
                    recompute=params.script.spatial_prior.recompute,
                    exp_dir=params.script.spatial_prior.exp_dir
                    )

if params.mode == 'script_mean_template':
    logger.info("Running script_mean_template.py")
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if params.script.mean_template.validation:
        shape_dl = get_eval_dl(scans_df, params, transformations=transformations)
    else:
        shape_dl, _ = get_train_val_dl(scans_df, params, transformations=transformations)
    plot_mean_volume(shape_dl, 
                    device=params.device, 
                    output_dir=params.script.save_dir,
                    temp_dir=params.script.temp_dir,
                    df_name=params.script.mean_template.df_name,
                    fig_name=params.script.mean_template.fig_name,
                    progress_bar=params.script.mean_template.progress_bar,
                    recompute=params.script.mean_template.recompute,
                    )

if params.mode == 'script_visibility_rate':
    logger.info("Running script_visibility_rate_fig.py")
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # Light loaders over indices (get_metadata), only for the chosen subset, passed to the script.
    visibility_loaders = select_subset_loaders(scans_df, params, params.script.visibility_rate.subset)
    create_visibility_rate_plot(visibility_loaders,
                    lmks=params.lmks,
                    save_dir=params.script.save_dir,
                    subset=params.script.visibility_rate.subset,
                    progress_bar=params.script.visibility_rate.progress_bar,
                    )

if params.mode == 'test':
    params.wandb.log = False
    logger.info("...... Evaluation mode has started  .......")
    # Initialize model, loss, optimizer
    model, criteria, optimizer, multi_noise_loss, _ = get_fresh_model(params)
    experiment_dir = params.checkpoint
    model_dir = experiment_dir + '/' + params.validation.use_model + '.pt'
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"Model directory {model_dir} does not exist.")
    
    model, optimizer, epoch, best_val_loss = load_checkpoint(model, optimizer, model_dir) 
    logger.info(f"\n--- Testing {params.validation.use_model} model from {model_dir} --- \n")
    
    # test_patients = getattr(params, 'test_patients', [''])
    logger.info(f"The selected patient(s) are {params.test_patients} .")
    scans_df.loc[scans_df['npid'].isin(params.test_patients), "set"] = 2
    # Filter test patients of 3dfetus first
    if params.split.test3dFetus and has_test_3dfetus_column(scans_df):
        scans_df = scans_df[scans_df["test_3DFetus"]]
        scans_df['set'] = 2
        logger.info(f"The dataframe is filtered with scan(s) that are on test list of 3DFetus. The new total number is {len(scans_df)} \n Check the the number of remaining test samples in the next lines.")
    # Filter test patients first, then fall back to the entire test subset, then to the val subset.
    test_dl = get_test_dl(scans_df.loc[scans_df['npid'].isin(params.test_patients)], params, transformations=transformations)
    if test_dl is None:
        logger.info("!__[U]__! Couldn't find test patients, switch to entire test subset.")
        test_dl = get_eval_dl(scans_df, params, transformations=transformations)
    logger.info(f"!__[U]__! Test subset size: {len(test_dl.dataset)}")

    eval_dict = namespace_to_dict(params.validation)
    loss_dict = namespace_to_dict(params.loss)
    eval_dict['loss_params'] = loss_dict
    test_loss, global_wandb_steps, test_scores  = infer_one_ep(
                model, 
                test_dl, 
                criteria, 
                multi_noise_loss if params.training.mnl else None,
                params.device,
                global_wandb_steps, 
                params.wandb.log,
                lmks = params.lmks,
                experiment_dir=experiment_dir,
                eval=True, 
                **eval_dict
            )
    
    logger.info(f"Test loss: {test_loss}")
    logger.info(f"Test scores: \n {test_scores.drop(['nsid'], axis=1).mean()}")
    save_test_scores(test_scores, experiment_dir)
