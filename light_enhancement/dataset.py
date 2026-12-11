import csv
import hashlib
import io
import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EXPERIMENTS = ROOT / "experiments"
OUTPUT = ROOT / "outputs"
SCENES = ("indoor", "outdoor", "backlight", "shadow", "night")
EXTENSIONS = {".png", ".jpg", ".jpeg"}
FIELDS = "dataset sample_id filename reference_path scene location lighting phone group_id split rotation_ccw".split()


def read_image(source, rotation_ccw=0):
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    with Image.open(source) as opened:
        if opened.format not in {"PNG", "JPEG"}:
            raise ValueError("仅支持 JPG、JPEG 和 PNG")
        rgb = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))
    if rotation_ccw:
        rgb = np.rot90(rgb, int(rotation_ccw) // 90)
    h, w = rgb.shape[:2]
    if max(w, h) > 1024:
        scale = 1024 / max(w, h)
        rgb = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return rgb.astype(np.float32) / 255, (w, h)


def read_manifest():
    return pd.read_csv(DATA / "metadata.csv", dtype=str, keep_default_na=False)


def build_manifest():
    public = ROOT.parent / "LOL-v1"
    rows = []
    for folder, split, expected in [("our485", "tune", 485), ("eval15", "test", 15)]:
        inputs = sorted((public / folder / "low").glob("*.png"), key=lambda p: int(p.stem))
        refs = {p.name for p in (public / folder / "high").glob("*.png")}
        if len(inputs) != expected or refs != {p.name for p in inputs}:
            raise ValueError(f"LOL-v1/{folder} 应有 {expected} 对同名 PNG，请核对下载")
        if split == "tune":
            inputs = sorted(random.Random(2026).sample(inputs, 30), key=lambda p: int(p.stem))
        for path in inputs:
            ref = public / folder / "high" / path.name
            rows.append(dict(dataset="LOL", sample_id=path.stem, group_id=path.stem, split=split,
                             filename=Path(os.path.relpath(path, DATA)).as_posix(),
                             reference_path=Path(os.path.relpath(ref, DATA)).as_posix()))
    for scene in SCENES:
        (DATA / "raw" / scene).mkdir(parents=True, exist_ok=True)
    (DATA / "reference").mkdir(exist_ok=True)
    phone_list = DATA / "phone.csv"
    if not phone_list.exists():
        with phone_list.open("w", encoding="utf-8-sig", newline="") as file:
            csv.writer(file).writerow(FIELDS)
    phone = pd.read_csv(phone_list, dtype=str, keep_default_na=False)
    if "rotation_ccw" not in phone:
        phone["rotation_ccw"] = ""
    if not phone.rotation_ccw.isin(["", "0", "90", "180", "270"]).all():
        raise ValueError("rotation_ccw 应为 0、90、180 或 270")
    if set(FIELDS) - set(phone):
        raise ValueError("phone.csv 缺少字段，请按 metadata.csv 表头填写")
    if len(phone):
        if (phone.dataset != "phone").any() or not phone.scene.isin(SCENES).all():
            raise ValueError("自摄样本需填写 dataset=phone 和有效的主场景")
        if not phone.split.isin(["tune", "test"]).all() or (phone.group_id == "").any():
            raise ValueError("自摄样本需填写 group_id 与 tune/test")
        if phone.groupby("group_id").split.nunique().max() > 1:
            raise ValueError("同一拍摄组跨越 tune/test")
        if phone.sample_id.duplicated().any() or not phone.sample_id.str.fullmatch(r"[\w-]+").all():
            raise ValueError("自摄编号应唯一，使用字母、数字、下划线或短横线")
        if (phone.filename == "").any():
            raise ValueError("自摄样本缺少输入文件路径")
        seen = {}
        for row in phone.itertuples():
            path = DATA / row.filename
            if path.is_file():
                digest = hashlib.sha256(path.read_bytes()).digest()
                if digest in seen:
                    raise ValueError(f"自摄原图重复：{seen[digest]} 和 {row.sample_id}")
                seen[digest] = row.sample_id
    rows.extend(phone.to_dict("records"))
    pd.DataFrame(rows, columns=FIELDS).to_csv(DATA / "metadata.csv", index=False, encoding="utf-8-sig")
    return read_manifest()
