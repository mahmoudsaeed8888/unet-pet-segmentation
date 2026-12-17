"""Shared preprocessing, prediction and post-processing.

The notebook and the web app import the same functions, so the app applies
exactly the preprocessing used in training.
"""
import numpy as np
import cv2
import torch
from PIL import Image, ImageOps
from scipy import ndimage
from skimage import measure as skm

IMG_SIZE = 128  # model input size (H = W)


# ---------------------------------------------------------------- preprocessing
def read_image(src) -> np.ndarray:
    """Open a file path or file-like object as uint8 HxWx3 RGB.

    Phone photos are often stored sideways with an EXIF 'rotate' tag;
    exif_transpose applies it so the model sees the photo upright.
    """
    with Image.open(src) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))



def resize_for_model(img_rgb: np.ndarray) -> np.ndarray:
    """uint8 HxWx3 RGB -> uint8 IMG_SIZE x IMG_SIZE x 3."""
    return cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def to_tensor(img_small: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 -> float tensor 1x3xHxW in [0, 1]."""
    t = torch.from_numpy(img_small).permute(2, 0, 1).float() / 255.0
    return t.unsqueeze(0)


def preprocess(img_rgb: np.ndarray) -> torch.Tensor:
    return to_tensor(resize_for_model(img_rgb))


# ------------------------------------------------------------------- prediction
@torch.no_grad()
def predict_prob(model, img_rgb: np.ndarray, device="cpu") -> np.ndarray:
    """Probability map (float32, 0..1) resized back to the original image size."""
    h, w = img_rgb.shape[:2]
    x = preprocess(img_rgb).to(device)
    prob = torch.sigmoid(model(x))[0, 0].float().cpu().numpy()
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)


# -------------------------------------------------------------- post-processing
def postprocess(prob: np.ndarray, threshold: float = 0.5, min_area_frac: float = 0.005) -> np.ndarray:
    """Threshold -> opening/closing -> remove small components -> fill holes.

    Returns a uint8 mask (0/1) with the same size as `prob`.
    """
    mask = (prob >= threshold).astype(np.uint8)
    h, w = mask.shape
    k = max(3, int(round(min(h, w) / 100)) | 1)  # odd kernel, scales with image size
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # removes small specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # closes small gaps
    # remove components smaller than min_area_frac of the image
    labels = skm.label(mask, connectivity=2)
    min_area = min_area_frac * h * w
    for region in skm.regionprops(labels):
        if region.area < min_area:
            mask[labels == region.label] = 0
    mask = ndimage.binary_fill_holes(mask).astype(np.uint8)
    return mask


def measure(mask: np.ndarray) -> dict:
    """Measurements from a binary mask: area %, object count and size of each object."""
    h, w = mask.shape
    labels = skm.label(mask, connectivity=2)
    objects = []
    for r in sorted(skm.regionprops(labels), key=lambda r: -r.area):
        minr, minc, maxr, maxc = r.bbox
        objects.append({
            "id": len(objects) + 1,
            "area_px": int(r.area),
            "area_pct": 100.0 * r.area / (h * w),
            "width_px": int(maxc - minc),
            "height_px": int(maxr - minr),
            "length_px": float(r.axis_major_length),  # longest axis of the fitted ellipse
        })
    return {
        "image_size": (w, h),
        "area_px": int(mask.sum()),
        "area_pct": 100.0 * mask.sum() / (h * w),
        "count": len(objects),
        "objects": objects,
    }


def overlay(img_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.5,
            color=(255, 80, 0)) -> np.ndarray:
    """Colour the mask on top of the image with the given opacity."""
    out = img_rgb.astype(np.float32).copy()
    c = np.array(color, dtype=np.float32)
    m = mask.astype(bool)
    out[m] = (1 - alpha) * out[m] + alpha * c
    return out.clip(0, 255).astype(np.uint8)
