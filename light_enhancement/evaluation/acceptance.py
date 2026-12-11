"""Run the algorithm, Streamlit and experiment checks from SOP sections 7 and 12."""
import io
import json
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest

from algorithms import METHODS, adaptive_parameters, clahe_lab, enhance, uint8
from dataset import DATA, EXPERIMENTS, OUTPUT, ROOT, SCENES, read_image, read_manifest
from evaluation.batch_evaluate import fixed
from evaluation.gamma_study import MEASURES, PAIR
from pipeline import METRICS, evaluate, export_zip


def check_summaries(detail, stats, methods, metrics):
    assert len(stats) == len(methods) * len(metrics)
    for metric in metrics:
        wide = detail.pivot(index="sample_id", columns="method", values=metric)[list(methods)]
        common = wide.dropna()
        summary = stats[stats.metric == metric].set_index("method").loc[list(methods)]
        assert summary.n_total.eq(len(wide)).all()
        np.testing.assert_array_equal(summary.n_valid, wide.count())
        assert summary.n_common.eq(len(common)).all()
        np.testing.assert_allclose(summary["mean"], common.mean(), atol=1e-10, rtol=0, equal_nan=True)
        differences = common.sub(common[methods[0]], axis=0)
        np.testing.assert_allclose(summary.delta, differences.mean(), atol=1e-10, rtol=0, equal_nan=True)


def verify_experiments(stored, manifest):
    pairs = pd.read_csv(OUTPUT / "gamma_detail.csv", dtype={"sample_id": str})
    pair_stats = pd.read_csv(OUTPUT / "gamma_summary.csv")
    test = manifest[manifest.split == "test"]
    phone = manifest[manifest.dataset == "phone"]
    assert phone.groupby("group_id").split.nunique().eq(1).all()
    assert len(phone) >= 200 and set(phone.scene) == set(SCENES)
    for frame, methods in [(stored, METHODS), (pairs, PAIR)]:
        expected = {(r.dataset, r.sample_id, method) for r in test.itertuples() for method in methods}
        assert len(frame) == len(expected)
        assert set(zip(frame.dataset, frame.sample_id, frame.method)) == expected
        assert frame.niqe.notna().all() and frame.output_path.is_unique
        assert all((ROOT / path).is_file() for path in frame.output_path)
        public = frame[frame.dataset == "LOL"]
        mobile = frame[frame.dataset == "phone"]
        assert public.status.eq("ok").all() and public[["psnr", "ssim"]].notna().all().all()
        assert mobile.status.eq("no_reference").all() and mobile[["psnr", "ssim"]].isna().all().all()
    check_summaries(stored[stored.dataset == "LOL"], pd.read_csv(OUTPUT / "summary_LOL.csv"), METHODS, METRICS)
    check_summaries(pairs[pairs.dataset == "LOL"], pair_stats[pair_stats.dataset == "LOL"], PAIR, MEASURES)
    phone_stats = pd.read_csv(OUTPUT / "summary_phone.csv")
    for scene in SCENES:
        check_summaries(stored[stored.scene == scene], phone_stats[phone_stats.scene == scene], METHODS, METRICS)
        check_summaries(pairs[pairs.scene == scene], pair_stats[pair_stats.scene == scene], PAIR, MEASURES)
    return len(pairs)


def main():
    dest = EXPERIMENTS / "acceptance"
    dest.mkdir(parents=True, exist_ok=True)
    entries = []

    def record(case, sample, result, file="", status="通过"):
        entries.append(dict(case=case, sample=sample, status=status, result=result, evidence=file))

    config = fixed()
    manifest = read_manifest()
    public = manifest.query("dataset == 'LOL' and split == 'test'").iloc[0].to_dict()
    image, _ = read_image(DATA / public["filename"])
    np.testing.assert_allclose(enhance(np.array([0.25], np.float32), "gamma", 0.5), [0.5])
    np.testing.assert_array_equal(enhance(image, "gamma", 1), image)
    record("Gamma 数值", "0.25 / LOL " + public["sample_id"], "γ=0.5 得 0.5；γ=1 全图逐像素一致")
    for value, expected_gray in [(0, 0), (0.16, 0.4), (0.3, 0.45), (0.6, 0.6), (1, 1)]:
        gray = np.full((128, 128, 3), value, np.float32)
        assert 0.5 <= adaptive_parameters(gray)["gamma"] <= 1
        np.testing.assert_allclose(enhance(gray, "adaptive_gamma"), expected_gray, atol=1e-6)
    record("自适应 Gamma 边界", "全黑、全白和三档灰度", "T=0.45，γ 在 [0.5,1] 内，0.3 映射至 0.45，亮图保持")
    examples = ROOT / "examples"
    shadow = next((examples / "phone").rglob("shadow_010.jpg"))
    lab = cv2.cvtColor(uint8(read_image(shadow)[0]), cv2.COLOR_RGB2LAB)
    result = clahe_lab(lab, config["clahe"])
    expected = cv2.createCLAHE(config["clahe"], (8, 8)).apply(lab[:, :, 0])
    np.testing.assert_array_equal(result[:, :, 0], expected)
    np.testing.assert_array_equal(result[:, :, 1:], lab[:, :, 1:])
    record("CLAHE 通道", shadow.stem, f"clipLimit={config['clahe']}；8×8；L 与 OpenCV 相同，a、b 均逐像素一致")
    gray = np.full((200, 256, 3), 0.35, np.float32)
    for sigma in (15, 30, 80):
        np.testing.assert_allclose(enhance(gray, "retinex", sigma), gray, atol=1e-6)
    record("Retinex 均匀灰图", "0.35 均匀灰图", "三个候选尺度均输出有限值并保留原亮度")
    identical, _ = evaluate(dict(public, reference_path=public["filename"]), config, methods=["original"])
    assert identical[0]["ssim"] == 1 and np.isposinf(identical[0]["psnr"])
    record("相同输入与参考", public["sample_id"], "基线 SSIM=1，PSNR=+∞")

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    def run():
        app.button[0].click().run()
        assert not app.exception, app.exception
        return app.session_state["last_run"]
    table, _ = run()
    assert len(table) == 4 and table.reference_path.eq(public["reference_path"]).all()
    stored = pd.read_csv(OUTPUT / "results.csv", dtype={"sample_id": str})
    target = stored[(stored.dataset == "LOL") & (stored.sample_id == public["sample_id"])]
    np.testing.assert_allclose(table[list(METRICS)], target[list(METRICS)], atol=5e-5, rtol=0)
    record("界面公开配对、固定配置重算", public["sample_id"], f"四行同参考，三指标与正式结果误差小于 0.00005；{config}",
           "outputs/results.csv")
    pair_count = verify_experiments(stored, manifest)
    record("主实验和扩展统计复算", "LOL 与五类手机测试集",
           f"主实验 {len(stored)} 行，改进对照 {pair_count} 行，全部指标总数、有效数、共同数、均值和差值相符",
           "outputs/summary_LOL.csv、summary_phone.csv、gamma_summary.csv")

    app.radio[0].set_value("上传图片").run()
    name = "demo.jpg"
    payload = next((examples / "phone").rglob("backlight_001.jpg")).read_bytes()
    app.file_uploader(key="inputs").set_value([(name, payload, "image/jpeg")]).run()
    app.selectbox[0].set_value("backlight").run()
    first, first_images = run()
    saved = stored[stored.sample_id == "backlight_001"]
    assert list(first.method) == list(METHODS) and len(first_images) == 4
    np.testing.assert_allclose(first.niqe, saved.niqe, atol=5e-5, rtol=0)
    assert first.psnr.isna().all() and first.ssim.isna().all() and first.niqe.notna().all()
    assert any("不适用" in m.value for m in app.markdown)
    app.slider[0].set_value(0.8)
    changed, changed_images = run()
    key = "upload/U001/gamma.png"
    first_gamma = first[first.method == "gamma"].iloc[0]
    changed_gamma = changed[changed.method == "gamma"].iloc[0]
    assert first_images[key] != changed_images[key] and first_gamma.niqe != changed_gamma.niqe
    assert json.loads(changed_gamma.parameters)["gamma"] == 0.8
    record("手机重算、无参考单图与滑块", "backlight_001",
           f"Gamma 0.5→0.8，PNG 改变，NIQE {first_gamma.niqe:.5f}→{changed_gamma.niqe:.5f}，PSNR/SSIM 显示不适用")
    # Upload a second image with a duplicate name and a corrupt PNG.
    other = next((examples / "phone").rglob("night_004.jpg")).read_bytes()
    uploader = app.file_uploader(key="inputs")
    uploader.set_value([(name, payload, "image/jpeg"), (name, other, "image/jpeg"),
                        ("broken.png", b"corrupt", "image/png")]).run()
    scene_widgets = [widget for widget in app.selectbox if widget.label == "主场景"]
    scene_widgets[0].set_value("backlight")
    scene_widgets[1].set_value("night")
    batch, images = run()
    assert len(batch) == 12 and batch[batch.sample_id == "U003"].status.eq("failed").all()
    assert batch[batch.sample_id == "U002"].niqe.notna().all()
    np.testing.assert_allclose(batch[batch.sample_id == "U001"].niqe, changed.niqe, atol=5e-5)
    app.multiselect(key="result_scenes_upload").set_value(["backlight"]).run()
    filtered = app.dataframe[0].value
    assert set(filtered.sample_id) == {"U001"} and len(filtered) == 4
    assert len(app.get("download_button")) == 2
    filtered.to_csv(dest / "backlight.csv", index=False, encoding="utf-8-sig")
    archive = export_zip(filtered, images)
    assert set(ZipFile(io.BytesIO(archive)).namelist()) == set(filtered.output_path)
    (dest / "backlight.zip").write_bytes(archive)
    batch.to_csv(dest / "mixed_batch.csv", index=False, encoding="utf-8-sig")
    record("批量、重名、损坏文件与筛选", "U001=backlight_001、U002=night_004、U003=broken.png",
           "Gamma=0.8；两张同名输入编号独立；损坏图保留四行失败；单图和批量 NIQE 一致；逆光筛选返回四行、四张 PNG",
           "experiments/acceptance/backlight.csv、backlight.zip、mixed_batch.csv")
    # Exercise the distributed sample files through the upload control, including the alignment decision.
    app.file_uploader(key="inputs").set_value([("low.png", (examples / "low.png").read_bytes(), "image/png")]).run()
    ref_widget = next(widget for widget in app.file_uploader if widget.label == "对应参考图")
    ref_widget.set_value(("reference.png", (examples / "reference.png").read_bytes(), "image/png")).run()
    unaligned, _ = run()
    assert unaligned.psnr.isna().all() and unaligned.ssim.isna().all() and unaligned.niqe.notna().all()
    app.checkbox[0].set_value(True)
    paired, _ = run()
    assert paired[list(METRICS)].notna().all().all()
    paired.to_csv(dest / "synthetic_pair.csv", index=False, encoding="utf-8-sig")
    app.radio[0].set_value("本地目录").run()
    record("配对上传", "程序生成测试图 low/reference", "未确认时仅计 NIQE，确认后每行三项均有效",
           "examples/、experiments/acceptance/synthetic_pair.csv")
    app.text_input[0].set_value(str(examples / "phone")).run()
    selector = next(widget for widget in app.multiselect if widget.label == "增强方法")
    selector.set_value([*METHODS[1:], "adaptive_gamma"])
    folder_rows, folder_images = run()
    assert len(folder_rows) == len(folder_images) == 25 and folder_rows.niqe.notna().all()
    assert set(folder_rows.scene) == set(SCENES)
    adaptive = folder_rows[folder_rows.method == "adaptive_gamma"]
    study = pd.read_csv(OUTPUT / "gamma_detail.csv").query("method == 'adaptive_gamma'").set_index("sample_id")
    for row in adaptive.itertuples():
        sid = row.filename.split("/")[-1].split(".")[0]
        assert sid.startswith(row.scene + "_")
        assert json.loads(row.parameters) == json.loads(study.loc[sid, "parameters"])
        np.testing.assert_allclose(row.niqe, study.loc[sid, "niqe"], atol=5e-5, rtol=0)
    for scene in SCENES:
        app.multiselect(key="result_scenes_directory").set_value([scene]).run()
        view = app.dataframe[0].value
        assert len(view) == 5 and view.scene.eq(scene).all()
        archive = export_zip(view, folder_images)
        with ZipFile(io.BytesIO(archive)) as exported:
            assert set(exported.namelist()) == set(view.output_path)
    folder_rows.to_csv(dest / "five_scenes.csv", index=False, encoding="utf-8-sig")
    record("中英文目录、五类筛选和自适应参数", "examples/phone",
           "五张图共 25 行。分别筛选每类返回 5 行及对应 PNG，自适应参数和 NIQE 与离线一致",
           "experiments/acceptance/five_scenes.csv")
    pd.DataFrame(entries).to_csv(EXPERIMENTS / "experiment_log.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(entries)[["case", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()
