import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from skimage import filters, transform
from typing import Tuple
from collections import OrderedDict
import io

class CFG:
    canvas_size = (952, 1360)
    projection2d = False

def conv_bn_mish(in_channels, out_channels, kernel_size,  stride=1, pad=0):
    return nn.Sequential(OrderedDict([
        ('conv', nn.Conv2d(in_channels, out_channels, kernel_size, stride, pad, bias=False)),
        ('bn', nn.BatchNorm2d(out_channels)),
        ('relu', nn.Mish()),
    ]))

def linear_bn_mish(in_features, out_features):
    return nn.Sequential(OrderedDict([
        ('fc', nn.Linear(in_features, out_features, bias=False)),  
        ('bn', nn.BatchNorm1d(out_features)),
        ('relu', nn.Mish()),
    ]))

class SigNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_space_size = 2048
        self.conv_layers = nn.Sequential(OrderedDict([
            ('conv1', conv_bn_mish(1, 96, 11, stride=4)),
            ('maxpool1', nn.MaxPool2d(3, 2)),
            ('conv2', conv_bn_mish(96, 256, 5, pad=2)),
            ('maxpool2', nn.MaxPool2d(3, 2)),
            ('conv3', conv_bn_mish(256, 384, 3, pad=1)),
            ('conv4', conv_bn_mish(384, 384, 3, pad=1)),
            ('conv5', conv_bn_mish(384, 256, 3, pad=1)),
            ('maxpool3', nn.MaxPool2d(3, 2)),
        ]))
        self.fc_layers = nn.Sequential(OrderedDict([
            ('fc1', linear_bn_mish(256 * 3 * 5, 2048)),
            ('fc2', linear_bn_mish(self.feature_space_size, self.feature_space_size)),
        ]))
    
    def forward_once(self, img):
        x = self.conv_layers(img)
        x = x.view(x.shape[0], 256 * 3 * 5)
        x = self.fc_layers(x)
        return x

class SiameseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SigNet()
        self.probs = nn.Linear(self.model.feature_space_size*2, 1)
        self.projection2d = nn.Linear(self.model.feature_space_size, 2)
    
    def forward_once(self, img):
        x = self.model.forward_once(img)
        return x

# Preprocessing Functions
def normalize_image(img: np.ndarray, canvas_size: Tuple[int, int] = (840, 1360)) -> np.ndarray:
    blur_radius = 2
    blurred_image = filters.gaussian(img, blur_radius, preserve_range=True)
    threshold = filters.threshold_otsu(img)
    binarized_image = blurred_image > threshold
    r, c = np.where(binarized_image == 0)
    if len(r) == 0 or len(c) == 0:
        return img
    r_center = int(r.mean() - r.min())
    c_center = int(c.mean() - c.min())
    cropped = img[r.min(): r.max(), c.min(): c.max()]
    
    img_rows, img_cols = cropped.shape
    max_rows, max_cols = canvas_size

    r_start = max_rows // 2 - r_center
    c_start = max_cols // 2 - c_center

    if img_rows > max_rows:
        r_start = 0
        difference = img_rows - max_rows
        crop_start = difference // 2
        cropped = cropped[crop_start:crop_start + max_rows, :]
        img_rows = max_rows
    else:
        extra_r = (r_start + img_rows) - max_rows
        if extra_r > 0:
            r_start -= extra_r
        if r_start < 0:
            r_start = 0

    if img_cols > max_cols:
        c_start = 0
        difference = img_cols - max_cols
        crop_start = difference // 2
        cropped = cropped[:, crop_start:crop_start + max_cols]
        img_cols = max_cols
    else:
        extra_c = (c_start + img_cols) - max_cols
        if extra_c > 0:
            c_start -= extra_c
        if c_start < 0:
            c_start = 0

    normalized_image = np.ones((max_rows, max_cols), dtype=np.uint8) * 255
    normalized_image[r_start:r_start + img_rows, c_start:c_start + img_cols] = cropped
    normalized_image[normalized_image > threshold] = 255
    return normalized_image

def resize_image(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    height, width = size
    width_ratio = float(img.shape[1]) / width
    height_ratio = float(img.shape[0]) / height
    if width_ratio > height_ratio:
        resize_height = height
        resize_width = int(round(img.shape[1] / height_ratio))
    else:
        resize_width = width
        resize_height = int(round(img.shape[0] / width_ratio))

    img = transform.resize(img, (resize_height, resize_width), mode='constant', anti_aliasing=True, preserve_range=True)
    img = img.astype(np.uint8)

    if width_ratio > height_ratio:
        start = int(round((resize_width-width)/2.0))
        return img[:, start:start + width]
    else:
        start = int(round((resize_height-height)/2.0))
        return img[start:start + height, :]

def crop_center(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    img_shape = img.shape
    start_y = (img_shape[0] - size[0]) // 2
    start_x = (img_shape[1] - size[1]) // 2
    return img[start_y: start_y + size[0], start_x:start_x + size[1]]

def preprocess_signature(img: np.ndarray,
                         canvas_size: Tuple[int, int] = CFG.canvas_size,
                         img_size: Tuple[int, int] = (256, 256),
                         input_size: Tuple[int, int] = (150, 220)) -> torch.Tensor:
    img = img.astype(np.uint8)
    centered = normalize_image(img, canvas_size)
    inverted = 255 - centered
    resized = resize_image(inverted, img_size)
    
    if input_size is not None and input_size != img_size:
        cropped = crop_center(resized, input_size)
    else:
        cropped = resized
        
    return torch.tensor(cropped).float()

class Predictor:
    def __init__(self, model_path: str):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = SiameseModel()
        
        # Determine paths securely
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
            
        self.model.load_state_dict(torch.load(model_path, map_location=self.device)['model'])
        self.model.to(self.device)
        self.model.eval()

    def load_img_from_bytes(self, image_bytes: bytes) -> torch.Tensor:
        img = Image.open(io.BytesIO(image_bytes)).convert("L")  # Convert to grayscale
        img_np = np.array(img)
        tensor_img = preprocess_signature(img_np)
        return tensor_img

    def predict(self, img1_bytes: bytes, img2_bytes: bytes) -> float:
        img1 = self.load_img_from_bytes(img1_bytes).to(self.device)
        img2 = self.load_img_from_bytes(img2_bytes).to(self.device)

        # Reshape to expected input size matching SiameseModel forward implementation
        img1 = img1.view(-1, 1, 150, 220).div(255.0)
        img2 = img2.view(-1, 1, 150, 220).div(255.0)

        with torch.no_grad():
            op1 = self.model.forward_once(img1)
            op2 = self.model.forward_once(img2)
            
            cos_sim = F.cosine_similarity(op1, op2)
            similarity_score = abs(cos_sim.item())
            
        return similarity_score

# Singleton instance initialized inside main.py
