import cv2
import numpy as np
import torch
import torchvision.transforms as T
import torchvision.models as models
import torch.nn as nn
from PIL import Image

def compute_geometric_ratios(keypoints_xy):
    """
    Module M4: Converts 17 COCO skeletal keypoints into a 32-dim
    scale-invariant bone-ratio vector normalized by torso length.
    """
    kp = np.array(keypoints_xy)
    if len(kp) < 17:
        return np.zeros(32, dtype=np.float32)

    def dist(i1, i2):
        return np.linalg.norm(kp[i1] - kp[i2])

    # Torso baseline: Midpoint of shoulders to midpoint of hips
    shoulder_mid = (kp[5] + kp[6]) / 2.0
    hip_mid = (kp[11] + kp[12]) / 2.0
    torso = np.linalg.norm(shoulder_mid - hip_mid) + 1e-6

    ratios = [
        dist(5, 6) / torso,    # Shoulder width
        dist(11, 12) / torso,  # Hip width
        dist(5, 7) / torso,    # Left Upper Arm
        dist(7, 9) / torso,    # Left Forearm
        dist(6, 8) / torso,    # Right Upper Arm
        dist(8, 10) / torso,   # Right Forearm
        dist(11, 13) / torso,  # Left Thigh
        dist(13, 15) / torso,  # Left Shin
        dist(12, 14) / torso,  # Right Thigh
        dist(14, 16) / torso   # Right Shin
    ]

    geo_vector = np.zeros(32, dtype=np.float32)
    geo_vector[:len(ratios)] = ratios
    return geo_vector

class AppearanceExtractor:
    """
    Module M3: Extracts a 512-dim normalized appearance embedding
    from a cropped person image.
    """
    def __init__(self):
        # 512-dim feature extractor using ResNet backbone
        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.model.fc = nn.Linear(self.model.fc.in_features, 512)
        self.model.eval()
        self.transform = T.Compose([
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def extract(self, crop_bgr):
        if crop_bgr is None or crop_bgr.size == 0:
            return np.zeros(512, dtype=np.float32)
        
        img_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(Image.fromarray(img_rgb)).unsqueeze(0)
        with torch.no_grad():
            vec = self.model(tensor).squeeze().cpu().numpy()
        # L2 Normalization
        norm = np.linalg.norm(vec) + 1e-6
        return (vec / norm).astype(np.float32)