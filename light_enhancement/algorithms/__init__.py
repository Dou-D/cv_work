import cv2
import numpy as np

METHODS = ("original", "gamma", "clahe", "retinex")
ADAPTIVE_TARGET = 0.45
CANDIDATES = {"gamma": [0.5, 0.8, 1.2, 1.5], "clahe": [1.5, 2.0, 3.0], "retinex": [15, 30, 80]}


def uint8(image):
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)


def clahe_lab(lab, clip_limit):
    light, a, b = cv2.split(lab)
    light = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8)).apply(light)
    return cv2.merge((light, a, b))


def adaptive_parameters(image):
    mean = float(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).mean())
    bounded = np.clip(mean, 1e-6, 1 - 1e-6)
    gamma = float(np.clip(np.log(ADAPTIVE_TARGET) / np.log(bounded), 0.5, 1.0))
    return {"mean": mean, "target": ADAPTIVE_TARGET, "gamma": gamma}


def enhance(image, method, value=None):
    if method == "original":
        return image
    if method == "adaptive_gamma":
        value = adaptive_parameters(image)["gamma"]
    if method in ("gamma", "adaptive_gamma"):
        return np.power(image, np.float32(value))
    if method == "clahe":
        lab = cv2.cvtColor(uint8(image), cv2.COLOR_RGB2LAB)
        rgb = cv2.cvtColor(clahe_lab(lab, value), cv2.COLOR_LAB2RGB)
        return rgb.astype(np.float32) / 255
    if method != "retinex":
        raise ValueError(f"未知算法 {method}")
    ycc = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
    y = ycc[:, :, 0]
    if np.ptp(y) == 0:
        return image.copy()
    light = cv2.GaussianBlur(y, (0, 0), sigmaX=float(value))
    reflectance = np.log(y + 1e-6) - np.log(light + 1e-6)
    lo, hi = np.percentile(reflectance, (1, 99))
    if hi - lo <= 1e-6:
        return image.copy()
    ycc[:, :, 0] = np.clip((reflectance - lo) / (hi - lo), 0, 1)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB).clip(0, 1)


def parameters(method, value):
    if method == "gamma":
        return {"gamma": value}
    if method == "clahe":
        return {"clipLimit": value, "tileGridSize": [8, 8]}
    if method == "retinex":
        return {"sigma": value, "channel": "Y", "percentiles": [1, 99], "epsilon": 1e-6}
    return {}
