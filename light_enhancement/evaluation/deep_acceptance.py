"""Acceptance checks for the official pretrained deep models."""

import json

import numpy as np
import pandas as pd

from dataset import DATA, OUTPUT, read_manifest, read_image
from deep_models import RETINEXFORMER_WEIGHT, ZERO_DCE_WEIGHT, deep_model_registry, enhance_deep


def main():
    assert ZERO_DCE_WEIGHT.is_file() and ZERO_DCE_WEIGHT.stat().st_size > 100_000
    assert RETINEXFORMER_WEIGHT.is_file() and RETINEXFORMER_WEIGHT.stat().st_size > 1_000_000
    registry = deep_model_registry()
    manifest = read_manifest()
    sample = manifest.query("dataset == 'LOL' and split == 'test'").iloc[0]
    image, _ = read_image(DATA / sample.filename)
    results = {}
    for method in ("zero_dce", "retinexformer"):
        output, runtime_ms = enhance_deep(image, method)
        assert output.shape == image.shape
        assert output.dtype == np.float32
        assert np.isfinite(output).all()
        assert np.all((output >= 0) & (output <= 1))
        results[method] = {"shape": list(output.shape), "runtime_ms": runtime_ms}

    table = pd.read_csv(OUTPUT / "results_extended.csv")
    for dataset, count in (("LOL", 15), ("phone", 182)):
        subset = table[(table.dataset == dataset) & table.method.isin(("zero_dce", "retinexformer"))]
        assert len(subset) == count * 2
        assert subset.status.eq("ok" if dataset == "LOL" else "no_reference").all()
        assert subset.niqe.notna().all()
        if dataset == "LOL":
            assert subset.psnr.notna().all() and subset.ssim.notna().all()
        else:
            assert subset.psnr.isna().all() and subset.ssim.isna().all()

    evidence = {
        "weights_present": True,
        "device": str(registry.device),
        "models_eval": all(not model.training for model in registry.models.values()),
        "sample_checks": results,
        "batch_checks": {"LOL": 15, "phone": 182},
    }
    (OUTPUT / "deep_acceptance.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
