"""Run the extended comparison with the two official pretrained models."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from algorithms import METHODS
from dataset import EXPERIMENTS, OUTPUT, ROOT, SCENES, build_manifest, read_manifest
from deep_models import RETINEXFORMER_WEIGHT, ZERO_DCE_WEIGHT, deep_model_registry
from evaluation.batch_evaluate import case_figure, fixed
from pipeline import evaluate, summarize


EXTENDED_METHODS = (*METHODS, "zero_dce", "retinexformer")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_config():
    registry = deep_model_registry()
    record = {
        "methods": list(EXTENDED_METHODS),
        "traditional_config": fixed(),
        "models": {
            "zero_dce": {
                "weight": str(ZERO_DCE_WEIGHT.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256(ZERO_DCE_WEIGHT),
                "source": "https://github.com/Li-Chongyi/Zero-DCE",
                "checkpoint": "Epoch99.pth",
                "license": "Attribution-NonCommercial 4.0 International License, academic research only",
            },
            "retinexformer": {
                "weight": str(RETINEXFORMER_WEIGHT.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256(RETINEXFORMER_WEIGHT),
                "source": "https://github.com/caiyuanhao1998/Retinexformer",
                "model_repository": "https://huggingface.co/CaiYuanhao/Retinexformer",
                "checkpoint": "LOL_v1.pth",
                "architecture": {"n_feat": 40, "stage": 1, "num_blocks": [1, 2, 2]},
                "gt_mean": False,
                "self_ensemble": False,
                "license": "MIT",
            },
        },
        "device": str(registry.device),
        "preprocessing": "EXIF transpose, RGB float32 [0,1], longest side <=1024, reflect padding to multiple of 4",
        "training": "No local retraining. Official pretrained weights are used for inference.",
    }
    destination = OUTPUT / "deep_model_config.json"
    destination.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def run(manifest):
    cfg = fixed()
    methods = EXTENDED_METHODS
    rows = []
    tests = manifest[manifest.split == "test"].to_dict("records")
    destination = OUTPUT / "enhanced_extended"
    for index, sample in enumerate(tests, 1):
        batch, _ = evaluate(sample, cfg, methods=methods, save_dir=destination)
        rows.extend(batch)
        if index % 10 == 0 or index == len(tests):
            print(f"已完成 {index}/{len(tests)} 个样本", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "results_extended.csv", index=False, encoding="utf-8-sig")
    frame[frame.method.isin(("zero_dce", "retinexformer"))].to_csv(
        OUTPUT / "deep_model_detail.csv", index=False, encoding="utf-8-sig"
    )

    lol = frame[frame.dataset == "LOL"]
    summarize(lol, methods=methods).to_csv(OUTPUT / "summary_extended_LOL.csv", index=False)
    phone = frame[frame.dataset == "phone"]
    scene_tables = []
    for scene in SCENES:
        scene_tables.append(summarize(phone[phone.scene == scene], methods=methods).assign(scene=scene))
    pd.concat(scene_tables, ignore_index=True).to_csv(OUTPUT / "summary_extended_phone.csv", index=False)

    figure_root = OUTPUT / "figures_extended"
    for sample_id in lol.sample_id.unique():
        case_figure(lol[lol.sample_id == sample_id], figure_root / f"LOL_{sample_id}.png")
    print(frame.groupby(["dataset", "method", "status"]).size().to_string(), flush=True)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["all", "manifest", "test"], default="all", nargs="?")
    args = parser.parse_args()
    EXPERIMENTS.mkdir(exist_ok=True)
    manifest = build_manifest() if args.step in {"all", "manifest"} else read_manifest()
    if args.step in {"all", "test"}:
        write_config()
        run(manifest)


if __name__ == "__main__":
    main()
