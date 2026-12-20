"""Official pretrained deep enhancement models used by the extended experiment.

The model classes follow the public implementations released by the authors of
Zero-DCE and Retinexformer.  Checkpoint files are deliberately kept outside
Git because they are downloaded artifacts.
"""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent.parent
MODEL_ROOT = ROOT / "models"
ZERO_DCE_WEIGHT = MODEL_ROOT / "zero_dce" / "Epoch99.pth"
RETINEXFORMER_WEIGHT = MODEL_ROOT / "retinexformer" / "LOL_v1.pth"


class ZeroDCE(nn.Module):
    """The official Zero-DCE DCE-Net and eight curve applications."""

    def __init__(self):
        super().__init__()
        features = 32
        self.relu = nn.ReLU(inplace=True)
        self.e_conv1 = nn.Conv2d(3, features, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(features, features, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(features, features, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(features, features, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(features * 2, features, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(features * 2, features, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(features * 2, 24, 3, 1, 1, bias=True)

    def forward(self, image):
        x1 = self.relu(self.e_conv1(image))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))
        curves = torch.tanh(self.e_conv7(torch.cat([x1, x6], dim=1)))
        result = image
        curve_slices = torch.chunk(curves, 8, dim=1)
        for curve in curve_slices:
            result = result + curve * (result.square() - result)
        return result


def _trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    def normal_cdf(value):
        return (1.0 + torch.erf(value / np.sqrt(2.0))) / 2.0

    with torch.no_grad():
        lower = normal_cdf(torch.tensor((a - mean) / std))
        upper = normal_cdf(torch.tensor((b - mean) / std))
        tensor.uniform_(2 * lower - 1, 2 * upper - 1)
        tensor.erfinv_()
        tensor.mul_(std * np.sqrt(2.0)).add_(mean).clamp_(min=a, max=b)
    return tensor


class _GELU(nn.Module):
    def forward(self, value):
        return F.gelu(value)


class _PreNorm(nn.Module):
    def __init__(self, dimension, function):
        super().__init__()
        self.fn = function
        self.norm = nn.LayerNorm(dimension)

    def forward(self, value, *args, **kwargs):
        return self.fn(self.norm(value), *args, **kwargs)


class _IlluminationEstimator(nn.Module):
    def __init__(self, middle_features, input_features=4, output_features=3):
        super().__init__()
        self.conv1 = nn.Conv2d(input_features, middle_features, 1, bias=True)
        self.depth_conv = nn.Conv2d(
            middle_features, middle_features, 5, padding=2, bias=True, groups=input_features
        )
        self.conv2 = nn.Conv2d(middle_features, output_features, 1, bias=True)

    def forward(self, image):
        mean_channel = image.mean(dim=1, keepdim=True)
        features = self.conv1(torch.cat([image, mean_channel], dim=1))
        illumination_features = self.depth_conv(features)
        illumination_map = self.conv2(illumination_features)
        return illumination_features, illumination_map


class _IlluminationGuidedMSA(nn.Module):
    def __init__(self, dimension, head_dimension=64, heads=8):
        super().__init__()
        self.num_heads = heads
        self.head_dimension = head_dimension
        self.to_q = nn.Linear(dimension, head_dimension * heads, bias=False)
        self.to_k = nn.Linear(dimension, head_dimension * heads, bias=False)
        self.to_v = nn.Linear(dimension, head_dimension * heads, bias=False)
        self.rescale = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Linear(head_dimension * heads, dimension, bias=True)
        self.pos_emb = nn.Sequential(
            nn.Conv2d(dimension, dimension, 3, 1, 1, bias=False, groups=dimension),
            _GELU(),
            nn.Conv2d(dimension, dimension, 3, 1, 1, bias=False, groups=dimension),
        )
        self.dimension = dimension

    def forward(self, value, illumination_features):
        batch, height, width, channels = value.shape
        flattened = value.reshape(batch, height * width, channels)
        query = self.to_q(flattened)
        key = self.to_k(flattened)
        val = self.to_v(flattened)
        illumination = illumination_features.flatten(1, 2)

        def split_heads(tensor):
            return tensor.reshape(batch, height * width, self.num_heads, self.head_dimension).permute(0, 2, 1, 3)

        query, key, val, illumination = map(split_heads, (query, key, val, illumination))
        val = val * illumination
        query = F.normalize(query.transpose(-2, -1), dim=-1, p=2)
        key = F.normalize(key.transpose(-2, -1), dim=-1, p=2)
        val = val.transpose(-2, -1)
        attention = (key @ query.transpose(-2, -1)) * self.rescale
        attention = attention.softmax(dim=-1)
        attended = attention @ val
        attended = attended.permute(0, 3, 1, 2).reshape(batch, height * width, -1)
        output = self.proj(attended).view(batch, height, width, channels)
        positional = self.pos_emb(self.to_v(flattened).reshape(batch, height, width, channels).permute(0, 3, 1, 2))
        return output + positional.permute(0, 2, 3, 1)


class _FeedForward(nn.Module):
    def __init__(self, dimension, multiplier=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dimension, dimension * multiplier, 1, 1, bias=False),
            _GELU(),
            nn.Conv2d(dimension * multiplier, dimension * multiplier, 3, 1, 1,
                      bias=False, groups=dimension * multiplier),
            _GELU(),
            nn.Conv2d(dimension * multiplier, dimension, 1, 1, bias=False),
        )

    def forward(self, value):
        return self.net(value.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)


class _IGAB(nn.Module):
    def __init__(self, dimension, head_dimension=64, heads=8, blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.ModuleList([
                _IlluminationGuidedMSA(dimension, head_dimension, heads),
                _PreNorm(dimension, _FeedForward(dimension)),
            ])
            for _ in range(blocks)
        ])

    def forward(self, value, illumination_features):
        value = value.permute(0, 2, 3, 1)
        illumination = illumination_features.permute(0, 2, 3, 1)
        for attention, feed_forward in self.blocks:
            value = attention(value, illumination) + value
            value = feed_forward(value) + value
        return value.permute(0, 3, 1, 2)


class _Denoiser(nn.Module):
    def __init__(self, in_dim=3, out_dim=3, dimension=31, level=2, blocks=(1, 2, 2)):
        super().__init__()
        self.dimension = dimension
        self.level = level
        self.embedding = nn.Conv2d(in_dim, dimension, 3, 1, 1, bias=False)
        self.encoder_layers = nn.ModuleList()
        current = dimension
        for index in range(level):
            self.encoder_layers.append(nn.ModuleList([
                _IGAB(current, dimension, current // dimension, blocks[index]),
                nn.Conv2d(current, current * 2, 4, 2, 1, bias=False),
                nn.Conv2d(current, current * 2, 4, 2, 1, bias=False),
            ]))
            current *= 2
        self.bottleneck = _IGAB(current, dimension, current // dimension, blocks[-1])
        self.decoder_layers = nn.ModuleList()
        for index in range(level):
            self.decoder_layers.append(nn.ModuleList([
                nn.ConvTranspose2d(current, current // 2, 2, 2, 0),
                nn.Conv2d(current, current // 2, 1, 1, bias=False),
                _IGAB(current // 2, dimension, (current // 2) // dimension, blocks[level - 1 - index]),
            ]))
            current //= 2
        self.mapping = nn.Conv2d(dimension, out_dim, 3, 1, 1, bias=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, nn.Linear):
            _trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def forward(self, value, illumination_features):
        features = self.embedding(value)
        feature_skips = []
        illumination_skips = []
        for block, feature_down, illumination_down in self.encoder_layers:
            features = block(features, illumination_features)
            feature_skips.append(features)
            illumination_skips.append(illumination_features)
            features = feature_down(features)
            illumination_features = illumination_down(illumination_features)
        features = self.bottleneck(features, illumination_features)
        for index, (feature_up, fusion, block) in enumerate(self.decoder_layers):
            features = feature_up(features)
            features = fusion(torch.cat([features, feature_skips[self.level - 1 - index]], dim=1))
            illumination_features = illumination_skips[self.level - 1 - index]
            features = block(features, illumination_features)
        return self.mapping(features) + value


class Retinexformer(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, n_feat=31, stage=3, num_blocks=(1, 1, 1)):
        super().__init__()
        self.body = nn.Sequential(*[
            _RetinexformerStage(in_channels, out_channels, n_feat, num_blocks)
            for _ in range(stage)
        ])

    def forward(self, value):
        return self.body(value)


class _RetinexformerStage(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, n_feat=31, num_blocks=(1, 1, 1)):
        super().__init__()
        self.estimator = _IlluminationEstimator(n_feat)
        self.denoiser = _Denoiser(in_channels, out_channels, n_feat, level=2, blocks=num_blocks)

    def forward(self, image):
        illumination_features, illumination_map = self.estimator(image)
        input_image = image * illumination_map + image
        return self.denoiser(input_image, illumination_features)


class DeepModelRegistry:
    """Lazy model loader so the traditional algorithms need no model files."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        self.load_times = {}

    def _load(self, method):
        if method in self.models:
            return self.models[method]
        start = perf_counter()
        if method == "zero_dce":
            if not ZERO_DCE_WEIGHT.is_file():
                raise FileNotFoundError(f"缺少 Zero-DCE 权重：{ZERO_DCE_WEIGHT}")
            model = ZeroDCE()
            checkpoint = torch.load(ZERO_DCE_WEIGHT, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint, strict=True)
        elif method == "retinexformer":
            if not RETINEXFORMER_WEIGHT.is_file():
                raise FileNotFoundError(f"缺少 Retinexformer 权重：{RETINEXFORMER_WEIGHT}")
            model = Retinexformer(n_feat=40, stage=1, num_blocks=(1, 2, 2))
            checkpoint = torch.load(RETINEXFORMER_WEIGHT, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["params"], strict=True)
        else:
            raise ValueError(f"未知深度模型 {method}")
        model.to(self.device).eval()
        self.models[method] = model
        self.load_times[method] = (perf_counter() - start) * 1000
        return model

    def enhance(self, image, method):
        model = self._load(method)
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0).to(self.device)
        height, width = image.shape[:2]
        factor = 4
        padded_height = ((height + factor - 1) // factor) * factor
        padded_width = ((width + factor - 1) // factor) * factor
        pad_height = padded_height - height
        pad_width = padded_width - width
        if pad_height or pad_width:
            tensor = F.pad(tensor, (0, pad_width, 0, pad_height), mode="reflect")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        with torch.inference_mode():
            result = model(tensor)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        runtime_ms = (perf_counter() - start) * 1000
        result = result[:, :, :height, :width].clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError(f"{method} 输出包含 NaN 或无穷值")
        return result, runtime_ms

    def metadata(self, method):
        weight = ZERO_DCE_WEIGHT if method == "zero_dce" else RETINEXFORMER_WEIGHT
        return {
            "model": method,
            "device": str(self.device),
            "weights": str(weight.relative_to(ROOT)).replace("\\", "/"),
            "load_time_ms": self.load_times.get(method),
            "inference_mode": True,
            "gt_mean": False,
            "self_ensemble": False,
        }


_REGISTRY = None


def deep_model_registry():
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = DeepModelRegistry()
    return _REGISTRY


def enhance_deep(image, method):
    return deep_model_registry().enhance(image, method)


def deep_parameters(method):
    return deep_model_registry().metadata(method)
