import io
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from algorithms import METHODS, adaptive_parameters, enhance, parameters, uint8
from dataset import DATA, ROOT, read_image
from deep_models import deep_model_registry, deep_parameters, enhance_deep
from evaluation.metrics import score

METRICS = ("psnr", "ssim", "niqe")


def png_bytes(image):
    stream = io.BytesIO()
    Image.fromarray(uint8(image)).save(stream, format="PNG")
    return stream.getvalue()


def evaluate(sample, config, *, source=None, reference=None, aligned=True, methods=METHODS, save_dir=None):
    base = {k: sample.get(k, "") for k in ("dataset", "sample_id", "filename", "scene", "split", "reference_path")}
    error = ""
    ref_issue = ""
    target = None
    try:
        rotation = sample.get("rotation_ccw", "")
        image, original_size = read_image(source if source is not None else DATA / base["filename"], rotation)
        h, w = image.shape[:2]
        base.update(original_width=original_size[0], original_height=original_size[1], width=w, height=h)
    except Exception as exc:
        error = f"输入解码失败：{exc}"
    if not error:
        try:
            if not aligned:
                ref_issue = "参考未确认对齐"
            elif reference is None and not base["reference_path"]:
                ref_issue = "无参考图"
            else:
                target, ref_size = read_image(reference if reference is not None else DATA / base["reference_path"], rotation)
                if original_size != ref_size:
                    target = None
                    ref_issue = "校正方向后原始尺寸不一致"
        except Exception as exc:
            ref_issue = f"参考解码失败：{exc}"
    rows, images = [], {}
    for method in methods:
        value = config.get(method)
        row = dict(base, method=method, parameters=json.dumps(parameters(method, value)), psnr=None, ssim=None,
                   niqe=None, runtime_ms=None, brightness=None, contrast=None, highlight_fraction=None,
                   output_path="", status="failed", reason=error)
        rows.append(row)
        if error:
            continue
        try:
            start = perf_counter()
            if method == "adaptive_gamma":
                params = adaptive_parameters(image)
                result = enhance(image, "gamma", params["gamma"])
            elif method in ("zero_dce", "retinexformer"):
                result, runtime = enhance_deep(image, method)
            else:
                result = enhance(image, method, value)
            row["runtime_ms"] = runtime if method in ("zero_dce", "retinexformer") else (perf_counter() - start) * 1000
            if method == "adaptive_gamma":
                row["parameters"] = json.dumps(params)
            elif method in ("zero_dce", "retinexformer"):
                row["parameters"] = json.dumps(deep_parameters(method), ensure_ascii=False)
            luminance = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
            row.update(brightness=float(luminance.mean()), contrast=float(luminance.std()),
                       highlight_fraction=float((luminance >= 0.98).mean()))
        except Exception as exc:
            row["reason"] = f"增强失败：{exc}"
            continue
        issues = []
        if ref_issue:
            issues.append("PSNR/SSIM：" + ref_issue)
        for metric in METRICS:
            if metric != "niqe" and target is None:
                continue
            try:
                row[metric] = score(metric, result, target)
            except Exception as exc:
                issues.append(f"{metric.upper()}：{exc}")
        try:
            blob = png_bytes(result)
            if save_dir:
                path = save_dir / base["dataset"] / base["sample_id"] / (method + ".png")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(blob)
                row["output_path"] = path.relative_to(ROOT).as_posix()
            else:
                key = f"{base['dataset']}/{base['sample_id']}/{method}.png"
                images[key] = blob
                row["output_path"] = key
        except Exception as exc:
            issues.append(f"PNG：{exc}")
        row["reason"] = "；".join(issues)
        row["status"] = "partial" if issues else "ok"
        if issues == ["PSNR/SSIM：无参考图"]:
            row["status"] = "no_reference"
    return rows, images


def export_zip(table, images):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        for key in table.output_path:
            if key in images:
                archive.writestr(key, images[key])
    return stream.getvalue()


def summarize(frame, methods=METHODS, metrics=METRICS):
    records = []
    for metric in metrics:
        wide = frame.pivot(index="sample_id", columns="method", values=metric).reindex(columns=methods)
        common = wide.dropna()
        baseline = common[methods[0]]
        for method in methods:
            delta = common[method] - baseline
            delta = delta.mask(common[method].eq(baseline), 0)
            records.append(dict(metric=metric, method=method, n_total=len(wide), n_valid=int(wide[method].notna().sum()),
                                n_common=len(common), mean=common[method].mean(), delta=delta.mean()))
    return pd.DataFrame(records)
