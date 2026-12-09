from functools import lru_cache

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


@lru_cache(maxsize=1)
def niqe_model():
    import pyiqa
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return pyiqa.create_metric("niqe", device=device), device


def score(metric, image, reference=None):
    if metric == "psnr":
        if np.array_equal(image, reference):
            return float("inf")
        return float(peak_signal_noise_ratio(reference, image, data_range=1.0))
    if metric == "ssim":
        return float(structural_similarity(reference, image, data_range=1.0, channel_axis=-1))
    if metric != "niqe":
        raise ValueError(metric)
    import torch

    if min(image.shape[:2]) < 96 or (image.shape[0] // 96) * (image.shape[1] // 96) < 2:
        raise ValueError("NIQE 至少需要两个完整的 96×96 图块")
    model, device = niqe_model()
    tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0).to(device)
    with torch.inference_mode():
        result = float(model(tensor).item())
    if not np.isfinite(result):
        raise ValueError("自然图像统计量无有效解")
    return result
