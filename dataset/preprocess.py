import json
import logging
import os
import nrrd
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from scipy import ndimage
from tqdm import tqdm
import datetime

from dataset.utils.SonoNet import SonoNet
from dataset.standardization import standardize_with_gt, standardize_with_model
from doc.info.template import create_template
from dataset.prepro.config import Config

def get_table_template():
    # Ordered landmark names, used for the label column
    LMK_LIST = ["exR", "enR", "n", "enL", "exL", "acR", "aR", "prn", "aL", "acL", "sn",
                "chR", "cphR", "ls", "cphL", "chL", "li", "sl", "pg"]

    # Column layout follows the 3D Slicer markups fiducial format
    COLUMNS = ["id","x", "y", "z", "ow", "ox", "oy", "oz", "vis", "sel", "lock",
            "label", "desc", "associatedNodeID"]
    # Numeric zeros for every column, indexed 0..n-1
    n_lmk = len(LMK_LIST)
    template_table = pd.DataFrame(
        data=np.zeros((n_lmk, len(COLUMNS))),
        columns=COLUMNS,
    )
    # Text columns: ordered labels, empty desc
    template_table["label"] = LMK_LIST
    template_table["desc"] = ""
    template_table["id"] = np.arange(n_lmk)
    template_table["vis"] = np.ones((n_lmk,), dtype=int)
    return template_table
    
def get_spacing(header):
    """
    Extract voxel spacing from the NRRD header.

    Use the first three values from 'spacings' when available. If that
    operation fails, use the diagonal entries of 'space directions'.
    """
    try:
        spacing = header.get("spacings")[:3]

    except Exception:
        spacing = np.array([
            header["space directions"][0, 0],
            header["space directions"][1, 1],
            header["space directions"][2, 2],
        ])

    return spacing

def get_matrix_of_lmks(landmarks_df):
    """
    Convert the DataFrame of landmarks into a matrix in LPS (Left-Posterior-Superior) format.
    """
    x = abs(landmarks_df['x'].values)  # Flip x for LPS
    y = abs(landmarks_df['y'].values)  # Flip y for LPS
    z = abs(landmarks_df['z'].values)
    # Stack them together
    coords = np.array([x, y, z])
    
    return np.column_stack(coords).astype(np.float32)

def filter_3d_image(volume, filter_size=3, mode='reflect'):
    """
    Filter image with convolution filter kernel size of 3.
    """
    low_pass_filter = np.ones((filter_size,) * 3) / (filter_size ** 3)

    # Apply filtering for smoothing
    return ndimage.convolve(volume, low_pass_filter, mode=mode)

def save_transformed_landmarks(Lhat, lmk, output_csv_path, output_fscv_path):
    """
    Save transformed landmarks to CSV and FCSV files with predefined header lines.

    Parameters:
    - Lhat (np.ndarray): Array containing transformed landmark coordinates.
    - lmk (pd.DataFrame): DataFrame to copy structure from.
    - output_path (str): Directory path to save the files.
    - name (str): Base name for the output files.
    """
    # Copy structure of landmarks and update with transformed coordinates
    Lhat_df = lmk.copy()
    for idx in range(Lhat.shape[0]):
        Lhat_df.loc[idx, ['x', 'y', 'z']] = Lhat[idx, :]

    # Save CSV file
    Lhat_df.to_csv(output_csv_path, index=False)

    # Define the predefined lines for FCSV format
    predefined_lines = [
        "# Markups fiducial file version = 5.2\n",
        "# CoordinateSystem = LPS\n",
        "# columns = id,x,y,z,ow,ox,oy,oz,vis,sel,lock,label,desc,associatedNodeID\n"
    ]

    # Save FCSV file with predefined lines
    fcsv_path = output_fscv_path
    with open(fcsv_path, 'w') as f:
        # Write predefined lines
        f.writelines(predefined_lines)
        
        # Write each row as a comma-separated string
        f.writelines(','.join(map(str, row.values)) + '\n' for index, row in Lhat_df.iterrows())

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
    save_transformed_landmarks(
        landmarks_mm,
        landmarks_table,
        save_csv_path,
        save_lmk_path,
    )

def SonoNet_preprocess(volume, spacing, landmarks_mm, landmarks_table, save_im_path, save_csv_path, save_lmk_path, ct,
                          index_order='F', 
                          device='cuda', 
                          checkpoint_path="checkpoints/best_model_514", 
                          desired_size=[256, 256, 256], 
                          seed_val=42, 
                          int_rad=False, 
                          test_it=3, 
                          downsample=2
                          ):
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
    
    save_transformed_landmarks(
        landmarks_pix * spacing,
        landmarks_table,
        save_csv_path,
        save_lmk_path,
    )
    return ct

def fix_size(volume, spacing, landmarks_mm, landmarks_table, save_im_path, save_csv_path, save_lmk_path, ct,
             desired_size=[128, 128, 128], 
             index_order='F', 
             downsample=4
             ):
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
    save_transformed_landmarks(
        landmarks_pix * spacing,
        landmarks_table,
        save_csv_path,
        save_lmk_path,
    )
    return ct+1

def resample_GTaffine(volume, spacing, landmarks_mm, template_table, save_im_path, save_csv_path, save_lmk_path, ct, sample_name,
                      desired_size, index_order, desired_spacing=[1.0, 1.0, 1.0]
                      ):
    
    with open("doc/info//gt.txt") as f:
        filenames = f.read().splitlines()
    plane_metadata = json.loads(filenames[0])

    volume, spacing = resample_volume(volume, spacing, desired_size, desired_spacing)
    landmarks_pix = landmarks_mm / spacing
    template = create_template(spacing)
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
    save_transformed_landmarks(
        landmarks_pix * spacing,
        template_table,
        save_csv_path,
        save_lmk_path,
    )
    return ct

def preprocess_loop(df, index_order, sup_save_dir, filter_size, filter_mode, downsampling, desired_size, seed_val, test_it, int_rad, checkpoint_path, device,
                    mode='do_nothing', filter=True):
    print(mode)
    if not mode in ['do_nothing', '3DFetus128', 'resizeFix', 'gtAffine']:
        raise ValueError("Prepro mode should be one of the following: 'do_nothing', '3DFetus', 'resizeFix', 'gtAffine'.")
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
        elif mode == 'gtAffine':
            ct = resample_GTaffine(volume, spacing, landmarks_mm, template_table, save_im_path, save_csv_path, save_lmk_path, ct, sample["osid"],
                desired_size=desired_size, index_order=index_order)        
        t.set_description(f"Images processed ==> {ct}/{i+1} in {datetime.datetime.now()-curr} s. Average computing: {(datetime.datetime.now()-curr)/ct} ")

    return ct

# def prepare_sample_paths(dataframe, index, params):
#     """
#     Extract sample identifiers and construct input and output paths.

#     Preserve the original dataframe access and output-path concatenation.
#     """
#     image_path = os.path.join(dataframe.loc[index, "fscan"])
#     sample_name = dataframe.loc[index, "osid"]

#     save_image_path = (
#         params.ds.sys
#         + params.prepro.save_dir
#         + "/"
#         + dataframe.loc[index, "mscan"]
#     )

#     save_csv_path = (
#         params.ds.sys
#         + params.prepro.save_dir
#         + "/"
#         + dataframe.loc[index, "mcsv"]
#     )

#     save_landmark_path = (
#         params.ds.sys
#         + params.prepro.save_dir
#         + "/"
#         + dataframe.loc[index, "mlmk"]
#     )

#     landmark_path = dataframe.loc[index, "_fcsv"]

#     return (
#         image_path,
#         sample_name,
#         save_image_path,
#         save_csv_path,
#         save_landmark_path,
#         landmark_path,
#     )

# def load_landmark_table(
#     landmark_path,
#     sample_name,
#     dataframe,
#     index,
#     missing_count,
#     logger,
# ):
#     """
#     Load the landmark table and retain the original failure reporting.

#     Return None on loading failure so the future main loop can execute
#     the original continue statement.
#     """
#     try:
#         landmark_table = pd.read_csv(landmark_path)

#     except Exception as error:
#         logger.error(str(error))
#         missing_count += 1
#         logger.warning(
#             f"Could not load landmarks from {landmark_path} "
#             f"for {sample_name}! Skipping!! Count: {missing_count}"
#         )
#         landmark_table = None

#     return landmark_table, missing_count

# def swap_xz_coordinates(lmks):
#     """
#     Swaps the x and z coordinates of each landmark point in the given array.

#     Args:
#         lmks (numpy.ndarray or torch.Tensor): A 2D array of landmarks with shape (N, 3), 
#                                               where N is the number of landmarks, and the 
#                                               coordinates are [x, y, z].
#     Returns:
#         numpy.ndarray or torch.Tensor: The array with x and z coordinates swapped.
#     """
#     lmks[:, [0, 2]] = lmks[:, [2, 0]]
#     return lmks
# def prepare_dataset_metadata(dataframe):
#     """
#     Extract filenames and scan directories, load ground-truth plane
#     metadata, and initialize the landmark-file availability flag.

#     The trimmed directory list is retained from the original code,
#     although it is not subsequently used there.
#     """
#     filenames = list(dataframe["fcaso"].values)
#     filedirs = list(dataframe["fscan"].values)

#     plane_metadata = json.loads(
#         get_file_list("doc/info//gt.txt")[0]
#     )

#     trimmed_filedirs = []

#     for filedir in filedirs:
#         parts = filedir.strip("/").split("/")
#         trimmed_filedirs.append("/".join(parts[3:]))

#     dataframe.loc[:, "csvfound"] = True

#     return filenames, filedirs, trimmed_filedirs, plane_metadata

# def create_output_directories(params):
#     """
#     Build and create the original output directory structure.

#     Directory creation retains the original existence checks and os.mkdir
#     calls rather than introducing recursive directory creation.
#     """
#     output_dir = os.path.join(
#         params.ds.sys,
#         params.prepro.save_dir,
#     )

#     landmarks_dir = os.path.join(output_dir, "landmarks")
#     volumes_dir = os.path.join(output_dir, "volumes")
#     csv_dir = os.path.join(landmarks_dir, "csv")
#     fcsv_dir = os.path.join(landmarks_dir, "fcsv")

#     directories = [
#         output_dir,
#         landmarks_dir,
#         volumes_dir,
#         csv_dir,
#         fcsv_dir,
#     ]
#     for directory in directories:
#         if not os.path.exists(directory):
#             os.mkdir(directory)

#     return output_dir, landmarks_dir, volumes_dir, csv_dir, fcsv_dir


# def preprocess(dataframe, params, logger=None):
#     if logger is None:
#         logger = logging.getLogger('my_project_logger') 

#     filenames, filedirs, trimmed_filedirs, plane_metadata = prepare_dataset_metadata(dataframe)
#     ct = 0
#     ct_not_found = 0
#     dataframe.loc[:, 'csvfound'] = True
#     create_output_directories(params)
#     index_order = params.prepro.index_order

#     # Restrict processing to the requested filenames when a sample list is provided.
#     sample_list = getattr(params.prepro, "sample_list", None)
#     print(sample_list)
#     for index, filename in tqdm(enumerate(filenames), total=len(filenames)):
#         image_path, sample_name, save_image_path, save_csv_path, save_landmark_path, landmark_path = prepare_sample_paths(dataframe, index, params)
#         if sample_list is not None and dataframe.loc[index, "npid"] not in sample_list:
#                 continue
#         # Skip processing if image already exists
#         if os.path.exists(save_image_path):
#             logger.warning("Attention! Image exists!")
#             continue

#         landmark_table, ct_not_found = load_landmark_table(landmark_path, sample_name, dataframe, index, ct_not_found, logger)
#         if landmark_table is None:
#             continue
#         if len(landmark_table) != 19:
#             logger.warning(
#                 "Something wrong!! Landmark count mismatch: %s",
#                 filename,
#             )

#         volume, header, spacing, template, landmarks_mm, landmarks_pix = load_volume_and_landmarks(image_path, landmark_table, index_order)
#         # volume = filter_3d_image(
#         #     volume,
#         #     params.prepro.filter.filter_size,
#         #     params.prepro.filter.mode,
#         # )

#         if params.prepro.path0: # Do nothing
#             template = create_template(spacing)
#             volume = np.transpose(volume, (2, 1, 0))
#             landmarks_pix = landmarks_mm / spacing

#         elif params.prepro.path1: # SonoNet 3DFetus
#             # Step 1
#             volume, spacing = downsample_volume(volume, spacing, downsample=params.prepro.downsampling_factor)
#             landmarks_pix = landmarks_mm / spacing
#             template = create_template(spacing)
#             # Step 2
#             volume, landmarks_pix, consistent = pad_volume(volume, landmarks_pix, params, logger) 
#             if not consistent:
#                 continue
#             # Step 3
#             model = initialize_gtpp_model(params.device, params.prepro.checkpoint_path)
#             # PyTorch transformation accepts ZYX.
#             volume = torch.permute(volume, (2, 1, 0))
#             volume, landmarks_pix, ct = standardize_with_model(params, model, params.device, volume, landmarks_pix, ct)
#             volume = volume.cpu().numpy().astype(np.float32)

#         elif params.prepro.path2: # GT alignment- PIPPI2026
#             volume, spacing = resample_volume(volume, spacing, params)
#             landmarks_pix = landmarks_mm / spacing
#             template = create_template(spacing)
#             # PyTorch transformation accepts ZYX.
#             volume = np.transpose(volume, (2, 1, 0))
#             volume, landmarks_pix, ct = standardize_with_gt(plane_metadata, sample_name, volume, spacing, landmarks_pix, ct, logger)

#         elif params.prepro.path3: # downsample-pad-standardize-resample 
#             # Step 1
#             volume, spacing = downsample_volume(volume, spacing, downsample=params.prepro.downsampling_factor)
#             landmarks_pix = landmarks_mm / spacing
#             template = create_template(spacing)
#             # Step 2
#             volume, landmarks_pix, consistent = pad_volume(volume, landmarks_pix, params, logger) 
#             if not consistent:
#                 continue
#             # Step 3
#             model = initialize_gtpp_model(params)
#             # PyTorch transformation accepts ZYX.
#             volume = torch.permute(volume, (2, 1, 0))
#             volume, landmarks_pix, ct = standardize_with_model(params, model, params.device, volume, landmarks_pix, ct)
#             volume = volume.cpu().numpy().astype(np.float32)
#             landmarks_mm = landmarks_pix * spacing
#             # Update spacing and resample volume.
#             volume, spacing = resample_volume(volume, spacing, params)
#             landmarks_pix = landmarks_mm / spacing
#             template = create_template(spacing)
            
#         elif params.prepro.path5: # resample-swap
#             volume, spacing = resample_volume(volume, spacing, params)
#             landmarks_pix = landmarks_mm / spacing
#             landmarks_pix = swap_xz_coordinates(landmarks_pix)
#             template = create_template(spacing)

#         # save_processed_sample(volume, landmarks_pix, spacing, template, landmark_table, save_image_path, save_csv_path, save_landmark_path, write_index_order)

#     return ct, ct_not_found, sample_list, params