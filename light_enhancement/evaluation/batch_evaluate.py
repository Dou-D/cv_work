import argparse
import json
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from algorithms import CANDIDATES, enhance
from dataset import DATA, EXPERIMENTS, OUTPUT, ROOT, SCENES, build_manifest, read_image, read_manifest
from evaluation.metrics import score
from pipeline import evaluate, summarize


def tune(manifest):
    pairs = manifest.query("dataset == 'LOL' and split == 'tune'")
    details = []
    for sample in pairs.itertuples():
        low, size = read_image(DATA / sample.filename)
        high, high_size = read_image(DATA / sample.reference_path)
        if size != high_size:
            raise ValueError(f"{sample.sample_id} 调参图像尺寸不匹配")
        for method, candidates in CANDIDATES.items():
            for value in candidates:
                row = dict(sample_id=sample.sample_id, method=method, value=value, reason="", ssim=None, psnr=None)
                try:
                    result = enhance(low, method, value)
                    row.update(ssim=score("ssim", result, high), psnr=score("psnr", result, high))
                except Exception as exc:
                    row["reason"] = str(exc)
                details.append(row)
    table = pd.DataFrame(details)
    table.to_csv(EXPERIMENTS / "tuning_detail.csv", index=False, encoding="utf-8-sig")
    config, summaries = {}, []
    for method, candidates in CANDIDATES.items():
        group = table[table.method == method].dropna(subset=["ssim", "psnr"])
        counts = group.groupby("sample_id").size()
        valid = group[group.sample_id.isin(counts[counts == len(candidates)].index)]
        if valid.empty:
            raise ValueError(f"{method} 无共同有效调参样本")
        scores = valid.groupby("value", as_index=False).agg(ssim=("ssim", "mean"), psnr=("psnr", "mean"),
                                                           n_common=("sample_id", "count"))
        scores = scores.sort_values(["ssim", "psnr", "value"], ascending=[False, False, True])
        winner = scores.iloc[0].value
        config[method] = int(winner) if method == "retinex" else float(winner)
        summaries.append(scores.assign(method=method, selected=scores.value == winner))
    pd.concat(summaries).to_csv(EXPERIMENTS / "tuning.csv", index=False)
    versions = {pkg: version(pkg) for pkg in ("pyiqa", "torch", "torchvision", "scikit-image", "opencv-python-headless",
                                              "numpy", "pandas", "Pillow", "streamlit")}
    record = dict(parameters=config, tune_ids=pairs.sample_id.tolist(), python=sys.version.split()[0],
                  versions=versions, preprocessing="EXIF transpose, RGB float32 [0,1], longest side <=1024 INTER_AREA")
    (EXPERIMENTS / "fixed_config.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(config, flush=True)


def fixed():
    return json.loads((EXPERIMENTS / "fixed_config.json").read_text(encoding="utf-8"))["parameters"]


def case_figure(group, destination, center=(0.5, 0.5)):
    # Use the same crop for all methods and mark it on the full frame.
    images = {}
    for row in group.itertuples():
        if not row.output_path:
            return
        with Image.open(ROOT / row.output_path) as im:
            images[row.method] = im.convert("RGB")
    w, h = images["original"].size
    side = max(1, min(w, h) // 3)
    x = max(0, min(w - side, int(w * center[0] - side / 2)))
    y = max(0, min(h - side, int(h * center[1] - side / 2)))
    tile = 244
    height = max(1, round(tile * h / w))
    # Bound portrait previews while preserving aspect ratio.
    height = min(300, height)
    canvas = Image.new("RGB", (tile*len(images), height+tile+36), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (method, img) in enumerate(images.items()):
        marked = img.copy()
        ImageDraw.Draw(marked).rectangle((x,y,x+side-1,y+side-1), outline="#f69b32", width=2)
        marked.thumbnail((tile, height))
        canvas.paste(marked, (i*tile+(tile-marked.width)//2, 32))
        draw.text((i*tile+8, 7), method.upper(), fill="black")
        canvas.paste(img.crop((x,y,x+side,y+side)).resize((tile,tile)), (i*tile, height+36))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def run(manifest):
    cfg = fixed()
    OUTPUT.mkdir(exist_ok=True)
    rows = []
    for sample in manifest[manifest.split == "test"].to_dict("records"):
        batch, _ = evaluate(sample, cfg, save_dir=OUTPUT / "enhanced")
        rows.extend(batch)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "results.csv", index=False, encoding="utf-8-sig")
    public = frame[frame.dataset == "LOL"]
    summarize(public).to_csv(OUTPUT / "summary_LOL.csv", index=False)
    phone = frame[frame.dataset == "phone"]
    groups = []
    for scene in SCENES:
        subset = phone[phone.scene == scene]
        stats = summarize(subset)
        groups.append(stats.assign(scene=scene))
    pd.concat(groups).to_csv(OUTPUT / "summary_phone.csv", index=False)
    for sid in public.sample_id.unique():
        case_figure(public[public.sample_id == sid], OUTPUT / "figures" / f"LOL_{sid}.png")
    print(frame.groupby(["dataset", "status"]).size().to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["all", "manifest", "tune", "test"])
    step = parser.parse_args().step
    EXPERIMENTS.mkdir(exist_ok=True)
    manifest = build_manifest() if step in ("all", "manifest") else read_manifest()
    print(manifest.groupby(["dataset", "split"]).size().to_string(), flush=True)
    if step in ("all", "tune"):
        tune(manifest)
    if step in ("all", "test"):
        run(manifest)


if __name__ == "__main__":
    main()
