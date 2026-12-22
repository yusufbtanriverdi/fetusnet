import torch
import torchvision.models.video as video_models
from torch import nn


class R3D_18(nn.Module):
    def __init__(self, num_landmarks, pretrained=False):
        super().__init__()
        # Load pre-trained 3D ResNet-34
        resnet34_3d = video_models.r3d_18(pretrained=pretrained)  # Using R3D-18 as a 3D backbone
        self.num_landmarks = num_landmarks
        self.backbone = nn.Sequential(*list(resnet34_3d.children())[:-2])  # Remove the fully connected layers
        
        # Fully Convolutional Network (FCN) head
        self.fcn_head = nn.Conv3d(512, 256, kernel_size=3, padding=1)
        self.fcn_output = nn.Conv3d(256, num_landmarks, kernel_size=1)

    def forward(self, x):
        # Repeat channels to mimic 3-channel input
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1, 1)  # Repeat the single channel 3 times
        # Backbone feature extraction
        features = self.backbone(x)
        fcn_features = self.fcn_head(features)
        fcn_output = self.fcn_output(fcn_features)
        return fcn_output
