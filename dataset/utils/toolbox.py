
import numpy as np
import pandas as pd
from config.parser import LMK_LIST     # Ordered landmark names, used for the label column

def get_table_template(lmk_list=LMK_LIST):
    # Column layout follows the 3D Slicer markups fiducial format
    COLUMNS = ["id","x", "y", "z", "ow", "ox", "oy", "oz", "vis", "sel", "lock",
            "label", "desc", "associatedNodeID"]
    # Numeric zeros for every column, indexed 0..n-1
    n_lmk = len(lmk_list)
    template_table = pd.DataFrame(
        data=np.zeros((n_lmk, len(COLUMNS))),
        columns=COLUMNS,
    )
    # Text columns: ordered labels, empty desc
    template_table["label"] = lmk_list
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

    except TypeError as _:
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


def save_landmarks(Lhat, Lhat_df, output_csv_path, output_fscv_path):
    """
    Save landmarks to a CSV file and to a 3D Slicer FCSV file.

    The input table is copied, so the caller's DataFrame is never modified.

    Args:
        Lhat (np.ndarray): Landmark coordinates in mm, shape (L, 3), same row order as Lhat_df.
        Lhat_df (pd.DataFrame): Markups table (see get_table_template) with one row per landmark.
        output_csv_path (str): Path of the CSV file to write.
        output_fscv_path (str): Path of the FCSV file to write.
    """
    # Copy structure of landmarks and update with transformed coordinates
    Lhat_df = Lhat_df.copy()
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
