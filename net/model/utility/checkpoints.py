
import os

import torch


def save_checkpoint(model, optimizer, epoch, val_loss, checkpoint_path=None):
    """
    Save a model checkpoint to the specified directory.

    Args:
        model (torch.nn.Module): The model to be saved.
        optimizer (torch.optim.Optimizer): The optimizer used for training.
        epoch (int): The current epoch number.
        val_loss (float): The validation loss at the current epoch.
        val_recall (float): The validation recall observed during validation.
        checkpoint_dir (str): Directory path to save the checkpoint.
    """
    # Create checkpoint dictionary
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
    }

    torch.save(checkpoint, checkpoint_path)
    # print(f"Checkpoint saved at {checkpoint_path}")

def load_checkpoint(model, optimizer, checkpoint_path):
    """
    Load a model checkpoint from the specified file path.

    Args:
        model (torch.nn.Module): The model to be loaded.
        optimizer (torch.optim.Optimizer): The optimizer to be loaded.
        checkpoint_path (str): File path of the checkpoint to load.

    Returns:
        tuple: Tuple containing the loaded model, optimizer, epoch number, and best validation loss.
    """
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path)

    # Load model state dictionary
    model.load_state_dict(checkpoint['model_state_dict'])

    # Load optimizer state dictionary
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Additional information
    epoch = checkpoint['epoch']
    val_loss = checkpoint['val_loss']

    return model, optimizer, epoch, val_loss


def read_checkpoint_val_loss(checkpoint_path):
    """
    Read only the validation loss stored in a checkpoint, without touching any model.

    Args:
        checkpoint_path (str): File path of the checkpoint.

    Returns:
        float: Validation loss saved with the checkpoint.
    """
    return torch.load(checkpoint_path)['val_loss']


def resume_training(model, optimizer, experiment_dir):
    """
    Restore model and optimizer from last.pt, and the best validation loss from best.pt.

    Args:
        model (torch.nn.Module): Freshly built model, receives the saved weights.
        optimizer (torch.optim.Optimizer): Freshly built optimizer, receives the saved state.
        experiment_dir (str): Directory of the experiment to resume.

    Returns:
        tuple: Model, optimizer, first epoch still to train (zero-based) and best validation loss.
    """
    last_path = os.path.join(experiment_dir, 'last.pt')
    best_path = os.path.join(experiment_dir, 'best.pt')
    if not os.path.exists(last_path):
        raise FileNotFoundError(f"Cannot resume, {last_path} does not exist.")

    model, optimizer, last_epoch, last_val_loss = load_checkpoint(model, optimizer, last_path)
    # The best loss is not the last one, fall back to the last one if best.pt was never written.
    best_val_loss = read_checkpoint_val_loss(best_path) if os.path.exists(best_path) else last_val_loss
    return model, optimizer, last_epoch + 1, best_val_loss
