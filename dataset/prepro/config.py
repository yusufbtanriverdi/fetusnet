import torch 

torch.pi = torch.acos(torch.zeros(1)).item() * 2

class Config(object):
    """Training configurations."""
    limit_translation = 0.5
    net = 'SN16'
    num_output_tr = 3      # Output translation
    num_output_rr = 4      # Output rotations
    latent = 128
    latent2 = 64
    last_bn = False
    test_it = 3
    int_rad = False
    seed_val = 42