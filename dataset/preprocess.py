import datetime
import json
import os

import nrrd
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from scipy import ndimage
from tqdm import tqdm

from dataset.prepro.config import Config
from dataset.standardization import standardize_with_gt, standardize_with_model
from dataset.utils.SonoNet import SonoNet
from doc.info.template import create_template
from dataset.utils.toolbox import save_landmarks, get_spacing, get_table_template, get_matrix_of_lmks

def filter_3d_image(volume, filter_size=3, mode='reflect'):
    """
    Filter image with convolution filter kernel size of 3.
    """
    low_pass_filter = np.ones((filter_size,) * 3) / (filter_size ** 3)

    # Apply filtering for smoothing
    return ndimage.convolve(volume, low_pass_filter, mode=mode)


def initialize_gtpp_model(device, checkpoint_path):
    """
    Initialize SonoNet, optionally load its checkpoint, and enable
    evaluation mode.
    """
    model_config = Config()

    model = SonoNet(
        model_config, 
        dropout_p=0.25,
    )
    model.to(device)

    # Restore the saved model weights when resuming is enabled.
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def downsample_volume(volume, spacing, downsample):
    """
    Apply the original stride-based volume downsampling.
    Landmark coordinates are not modified by this operation.
    """

    spacing = np.multiply(spacing, downsample)

    volume = volume[
        0:volume.shape[0]:downsample,
        0:volume.shape[1]:downsample,
        0:volume.shape[2]:downsample,
    ]
    return volume, spacing

def pad_volume(volume, landmarks_pix, desired_size):
    """
    Pad the volume to the configured size and shift landmark coordinates.

    Preserve the original padding arithmetic and tensor conversion.
    Return a validity flag so the main loop can retain its skip behavior.

    """
    diff_size = (
        np.array(desired_size) - np.array(volume.shape[0:3])
    )
    diff_size = diff_size / 2

    a = int(diff_size[2])
    b = int(diff_size[1])
    c = int(diff_size[0])

    # Determine the extra padding applied for odd size differences.
    if (diff_size[2] * 2) % 2 == 0:
        x = 0
    else:
        x = 1

    if (diff_size[1] * 2) % 2 == 0:
        y = 0
    else:
        y = 1

    if (diff_size[0] * 2) % 2 == 0:
        z = 0
    else:
        z = 1

    padding = torch.nn.ConstantPad3d(
        [a + x, a, b + y, b, c + z, c],
        0,
    )

    volume = torch.from_numpy(volume.astype(np.float32))
    volume = padding(volume)

    # Preserve the original dimension check before updating landmarks.
    if not np.array_equal(
        np.array(volume.shape),
        np.array(desired_size),
    ):
        return volume, landmarks_pix, False

    landmark_padding = np.array(
        [c + z, b + y, a + x],
        dtype=np.float64,
    )
    landmarks_pix += landmark_padding

    return volume, landmarks_pix, True

def resample_volume(volume, spacing, new_size, new_spacing):
    """
    Resample the volume to the configured spacing and size.

    Preserve the original SimpleITK setup and spacing update.
    Landmark coordinates are not modified in this step.
    """
    image = sitk.GetImageFromArray(volume)
    image.SetSpacing(spacing)
    
    # Configure output geometry and the interpolation method.
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetInterpolator(sitk.sitkBSpline)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())

    resampled_image = resampler.Execute(image)

    return sitk.GetArrayFromImage(resampled_image), new_spacing

def do_nothing(volume, spacing, landmarks_mm, landmarks_table, save_im_path, save_csv_path, save_lmk_path,
                          index_order='F'):

    template = create_template(spacing)
    # volume = np.transpose(volume, (2, 1, 0))
    
    nrrd.write(
        save_im_path,
        volume,
        header=template,
        index_order=index_order
    )
    save_landmarks(
        landmarks_mm,
        landmarks_table,
        save_csv_path,
        save_lmk_path,
    )

def SonoNet_preprocess(volume, spacing, landmarks_mm, landmarks_table, save_im_path, save_csv_path, save_lmk_path, ct,
                          index_order='F', 
                          device='cuda', 
                          checkpoint_path="checkpoints/best_model_514", 
                          desired_size=None, 
                          seed_val=42, 
                          int_rad=False, 
                          test_it=3, 
                          downsample=2
                          ):
    
    if desired_size is None: desired_size = [256, 256, 256]

    volume, spacing = downsample_volume(volume, spacing, downsample)
    landmarks_pix = landmarks_mm / spacing
    template = create_template(spacing)
    volume, landmarks_pix, cons = pad_volume(volume, landmarks_pix, desired_size) 
    if not cons:
        return ct
    model = initialize_gtpp_model(device, checkpoint_path)
    volume = torch.permute(volume, (2, 1, 0))
    volume, landmarks_pix, ct = standardize_with_model(model, device, volume, landmarks_pix, 
                                                       ct, 
                                                       desired_size, 
                                                       seed_val, int_rad, test_it)
    volume = torch.permute(volume, (2, 1, 0))
    volume = volume.cpu().numpy().astype(np.float32)
    # Hard coded to make 128x128x128
    volume, spacing = downsample_volume(volume, spacing, downsample)
    landmarks_pix = landmarks_pix / 2
    template = create_template(spacing)

    nrrd.write(
        save_im_path,
        volume,
        header=template,
        index_order=index_order
    )
    
    save_landmarks(
        landmarks_pix * spacing,
        landmarks_table,
        save_csv_path,
        save_lmk_path,
    )
    return ct

def fix_size(volume, spacing, landmarks_mm, landmarks_table, save_im_path, save_csv_path, save_lmk_path, ct,
             desired_size=None, 
             index_order='F', 
             downsample=4
             ):
    
    if desired_size is None:  desired_size = [128, 128, 128]    

    volume, spacing = downsample_volume(volume, spacing, downsample)
    landmarks_pix = landmarks_mm / spacing
    template = create_template(spacing)
    volume, landmarks_pix, cons = pad_volume(volume, landmarks_pix, desired_size) 
    if not cons:
        return ct
    volume = volume.cpu().numpy().astype(np.float32)
    nrrd.write(
        save_im_path,
        volume,
        header=template,
        index_order=index_order
    )
    save_landmarks(
        landmarks_pix * spacing,
        landmarks_table,
        save_csv_path,
        save_lmk_path,
    )
    return ct+1

def GTaffine(volume, spacing, landmarks_mm, template_table, save_im_path, save_csv_path, save_lmk_path, ct, sample_name,
             desired_size, index_order, desired_spacing=None, downsample=None                      
             ):

    if desired_spacing is None:  desired_spacing = [1.0, 1.0, 1.0]        

    with open("doc/info//gt.txt") as f:
        filenames = f.read().splitlines()
    plane_metadata = json.loads(filenames[0])

    if downsample is None:
        volume, spacing = resample_volume(volume, spacing, desired_size, desired_spacing)
        landmarks_pix = landmarks_mm / spacing
        template = create_template(spacing)
    else: 
        volume, spacing = downsample_volume(volume, spacing, downsample)
        landmarks_pix = landmarks_mm / spacing
        template = create_template(spacing)
        volume, landmarks_pix, cons = pad_volume(volume, landmarks_pix, desired_size) 
        if not cons:
            return ct
    
    volume = volume.cpu().numpy().astype(np.float32)
    # PyTorch transformation accepts ZYX.
    volume = np.transpose(volume, (2, 1, 0))
    volume, landmarks_pix, ct = standardize_with_gt(plane_metadata, sample_name, volume, spacing, landmarks_pix, ct)
    volume = np.transpose(volume, (2, 1, 0))
    
    nrrd.write(
        save_im_path,
        volume,
        header=template,
        index_order=index_order
    )
    save_landmarks(
        landmarks_pix * spacing,
        template_table,
        save_csv_path,
        save_lmk_path,
    )
    return ct

def preprocess_loop(df, index_order, sup_save_dir, filter_size, filter_mode, downsampling, desired_size, seed_val, test_it, int_rad, checkpoint_path, device,
                    mode='do_nothing', filter=True):
    print(mode)
    if not mode in ['do_nothing', '3DFetus128', 'resizeFix', 'resample_gtAffine', ]: # 'pad_gtAffine' 
        raise ValueError("Prepro mode should be one of the following: 'do_nothing', '3DFetus', 'resizeFix', 'resample_gtAffine'.") # 'pad_gtAffine' Out of service 
    # test_loaders(train_dl)
    landmarks_dir = os.path.join(sup_save_dir, "landmarks")
    volumes_dir = os.path.join(sup_save_dir, "volumes")
    csv_dir = os.path.join(landmarks_dir, "csv")
    fcsv_dir = os.path.join(landmarks_dir, "fcsv")

    directories = [
        sup_save_dir,
        landmarks_dir,
        volumes_dir,
        csv_dir,
        fcsv_dir,
    ]
    for directory in directories:
        if not os.path.exists(directory):
            os.mkdir(directory)

    ct = 0
    t = tqdm(np.arange(len(df)), desc="Processing...")
    curr = datetime.datetime.now()
    template_table = get_table_template()
    print(sup_save_dir)
    for i in t:
        sample = df.iloc[i]
        volume, header = nrrd.read(sample["fscan"], index_order=index_order)
        if len(volume.shape) == 4:
            volume=volume[:, :, :, 0]
        spacing = get_spacing(header)
        landmarks_table = pd.read_csv(sample["_fcsv"])
        landmarks_mm = get_matrix_of_lmks(landmarks_table)
        save_im_path, save_csv_path, save_lmk_path = os.path.join(sup_save_dir, sample["mscan"]), os.path.join(sup_save_dir, sample["mcsv"]), os.path.join(sup_save_dir, sample["mlmk"])
        if os.path.exists(save_im_path):
            ct +=1
            continue
        if filter:
            volume = filter_3d_image(
                volume,
                filter_size,
                filter_mode,
            )
        if mode == 'do_nothing':
            do_nothing(volume, spacing, landmarks_mm, template_table, save_im_path, save_csv_path, save_lmk_path, index_order)
            ct+=1
        elif mode == '3DFetus128':
            ct = SonoNet_preprocess(volume, spacing, landmarks_mm, template_table, save_im_path, save_csv_path, save_lmk_path, ct,
                                    device=device, 
                                    checkpoint_path=checkpoint_path, 
                                    desired_size=desired_size, 
                                    seed_val=seed_val, 
                                    int_rad=int_rad, 
                                    test_it=test_it, 
                                    downsample=downsampling
                                    )
        elif mode == 'resizeFix':
            ct = fix_size(volume, spacing, landmarks_mm, template_table, save_im_path, save_csv_path, save_lmk_path, ct, 
                desired_size=np.array(desired_size)/2, index_order=index_order, downsample=downsampling*2)
        elif mode == 'resample_gtAffine': # PIPPI
            ct = GTaffine(volume, spacing, landmarks_mm, template_table, save_im_path, save_csv_path, save_lmk_path, ct, sample["osid"],
                desired_size=desired_size, index_order=index_order)        
        # else:
        #     ct = GTaffine(volume, spacing, landmarks_mm, template_table, save_im_path, save_csv_path, save_lmk_path, ct, sample["osid"],
        #         desired_size=desired_size, index_order=index_order, downsample=downsampling)        

        if ct != 0:
            t.set_description(f"Images processed ==> {ct}/{i+1} in {datetime.datetime.now()-curr} s. Average computing: {(datetime.datetime.now()-curr)/ct} ")

    return ct
