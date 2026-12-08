import glob
import os

import nrrd
import numpy as np
from tqdm import tqdm

def extract_image(filename, index_order='C'):
    """Extract the image into a 3D numpy array [x, y, z]. As it was saved in RAS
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

def create_template(spacings):
    """ To save template header for your image. 
    This is to ensure you have correct numpy version as sometimes it might be a matter of conflict."""
    header = {
        "space": "left-posterior-superior",
        "space directions": np.array([
            [spacings[0], 0.0, 0.0],
            [0.0, spacings[1], 0.0],
            [0.0, 0.0, spacings[2]],
        ]),
        "kinds": ["domain", "domain", "domain"],
        "space units": ["mm", "mm", "mm"],
        "space origin": np.array([0.0, 0.0, 0.0]),
        "encoding": "raw",
    }
    # header = {
    #     'type': 'float',
    #     'dimension': 3,
    #     'sizes': [128, 128, 128],
    #     'kinds': ['space', 'space', 'space'],
    #     'endian': 'little',
    #     'encoding': 'raw',
    #     'spacings': np.array([1, 1, 1,]),
    #     'labels': np.array(["x", "y", "z"]),
    # }
    # with open("templates/2.pkl", "wb") as f:
    #     pickle.dump(header, f)

    return header

def header_matching(new_data_dir, old_data_dir):
    # Ensure output directory exists
    os.makedirs(new_data_dir, exist_ok=True)
    # Find all .nrrd files in volumes/
    nrrd_files = glob.glob(os.path.join(old_data_dir,"*.nrrd"))
    
    for name in tqdm(nrrd_files):
        data, header = extract_image(os.path.join(old_data_dir, name))
        try:
            p = header.get('spacings')[:3]
        except Exception:
            p = np.array([header['space directions'][0, 0],
                          header['space directions'][1, 1],
                          header['space directions'][2, 2]])
        template = create_template(spacings=p)
        nrrd.write(os.path.join(new_data_dir, name), data, header=template, index_order="F")
