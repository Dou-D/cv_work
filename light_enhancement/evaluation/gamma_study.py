"""Inspect phone tuning photos, then compare the two gamma rules on the frozen test set."""
import argparse
import json

import pandas as pd
from PIL import Image, ImageDraw

from algorithms import ADAPTIVE_TARGET, METHODS
from dataset import DATA, EXPERIMENTS, OUTPUT, SCENES, read_manifest
from evaluation.batch_evaluate import fixed
from pipeline import METRICS, evaluate, summarize

PAIR = ("gamma", "adaptive_gamma")
MEASURES = (*METRICS, "brightness", "contrast", "highlight_fraction", "runtime_ms")
CONFIG = EXPERIMENTS / "adaptive_config.json"


def settings(samples):
    return dict(target=ADAPTIVE_TARGET, gamma_bounds=[0.5, 1.0], epsilon=1e-6,
                gray="OpenCV RGB2GRAY", highlight_threshold=0.98,
                primary=fixed(), phone_tune_ids=samples.sample_id.tolist())


def inspect_tuning(samples):
    methods = (*METHODS, "adaptive_gamma")
    cfg = fixed()
    rows = []
    cache = OUTPUT / "enhanced"
    for i, sample in enumerate(samples.to_dict("records")):
        sid = sample["sample_id"]
        batch, _ = evaluate(sample, cfg, methods=methods, save_dir=cache)
        rows.extend(batch)
        if i % 8 == 0:
            sheet = Image.new("RGB", (1150, 8 * 166), "white")
            draw = ImageDraw.Draw(sheet)
        y = i % 8 * 166
        for j, row in enumerate(batch):
            if not row["output_path"]:
                raise ValueError(f"{sid} {row['reason']}")
            draw.text((j * 230, y), f"{sid} {row['method']}", fill="black")
            with Image.open(cache / "phone" / sid / (row["method"] + ".png")) as im:
                im.thumbnail((228, 148))
                sheet.paste(im, (j * 230, y + 16))
        if i % 8 == 7 or i == len(samples) - 1:
            dest = DATA / "processed" / f"tune_{i // 8 + 1}.jpg"
            dest.parent.mkdir(exist_ok=True, parents=True)
            sheet.crop((0, 0, 1150, y + 166)).save(dest, quality=92)
    pd.DataFrame(rows).to_csv(EXPERIMENTS / "phone_tuning.csv", index=False, encoding="utf-8-sig")
    CONFIG.write_text(json.dumps(settings(samples), indent=2), encoding="utf-8")


def compare(test):
    primary = pd.read_csv(OUTPUT / "results.csv", dtype={"sample_id": str}, keep_default_na=False,
                          na_values={metric: [""] for metric in MEASURES})
    baseline = primary[primary.method == "gamma"]
    keys = ["dataset", "sample_id", "filename", "scene", "split", "reference_path"]
    if not baseline[keys].reset_index(drop=True).equals(test[keys].reset_index(drop=True)):
        raise ValueError("固定 Gamma 结果与测试清单不匹配，请重跑主实验")
    cfg = fixed()
    if not baseline.parameters.map(lambda v: json.loads(v)["gamma"] == cfg["gamma"]).all():
        raise ValueError("主实验 Gamma 参数与调参记录不一致")
    rows = []
    for sample in test.to_dict("records"):
        batch, _ = evaluate(sample, cfg, methods=["adaptive_gamma"], save_dir=OUTPUT / "enhanced")
        rows.extend(batch)
    detail = pd.concat([baseline, pd.DataFrame(rows)], ignore_index=True)
    detail.to_csv(OUTPUT / "gamma_detail.csv", index=False, encoding="utf-8-sig")
    stats = []
    for scene in ("", *SCENES):
        dataset = "phone" if scene else "LOL"
        part = detail[(detail.dataset == dataset) & (detail.scene == scene)]
        stats.append(summarize(part, PAIR, MEASURES).assign(dataset=dataset, scene=scene))
    pd.concat(stats).to_csv(OUTPUT / "gamma_summary.csv", index=False)
    print(detail.groupby(["dataset", "method", "status"]).size().to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["tune", "test"])
    step = parser.parse_args().step
    manifest = read_manifest()
    tuning = manifest.query("dataset == 'phone' and split == 'tune'")
    if step == "tune":
        inspect_tuning(tuning)
    else:
        if json.loads(CONFIG.read_text(encoding="utf-8")) != settings(tuning):
            raise ValueError("调参记录与当前设置不一致，请先复核调参图")
        compare(manifest[manifest.split == "test"])


if __name__ == "__main__":
    main()
