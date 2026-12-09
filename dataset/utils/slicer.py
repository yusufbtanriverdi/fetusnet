import gc
import numpy as np
import torch
import torch.nn.functional as F

from dataset.utils.affine import affine_grid_generator_3D

def affine_grid_transform(moving_image, theta):
    N, D, H, W = moving_image.shape
    # Adding channel dimension
    moving_image = moving_image.unsqueeze(1)
    affine_grid = affine_grid_generator_3D(theta, (N, 1, D, H, W))
    predicted_image = F.grid_sample(moving_image, affine_grid)
    return predicted_image

def get_slices(config, image, rot, trans, factor=1):
    desi_s = np.array(config.model.desired_size)/factor
    batch_size = rot.shape[0]
    
    mat_rot = torch.zeros(batch_size, 3, 4)
    mat_rot[:,:, :3] = rot
    mat_rot[:,:,3] = trans
    # Translate image 
    image_i = affine_grid_transform(image, mat_rot)
    # Center image is the standard plane 
    c_idx = (np.array(desi_s)/2)+1
    slices = torch.zeros(batch_size,3,int(desi_s[0]),int(desi_s[1]))
    # Input slices to the network
    slices[:,0,:,:] = image_i[:,0,:,:,int(c_idx[2])]
    slices[:,1,:,:] = image_i[:,0,:,int(c_idx[1]),:]
    slices[:,2,:,:] = image_i[:,0,int(c_idx[0]),:,:]
    
    del image, mat_rot
    gc.collect() 
    return slices, image_i[:,0,:,:,:] 