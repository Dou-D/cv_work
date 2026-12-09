"""Run the algorithm, Streamlit and experiment checks from SOP sections 7 and 12."""
import io
import json
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest

from algorithms import METHODS, clahe_lab, enhance, uint8
from dataset import DATA, EXPERIMENTS, OUTPUT, ROOT, read_image, read_manifest
from evaluation.batch_evaluate import fixed
from pipeline import METRICS, evaluate, export_zip


def main():
    dest = EXPERIMENTS / "acceptance"
    dest.mkdir(parents=True, exist_ok=True)
    entries = []

    def record(case, sample, result, file="", status="通过"):
        entries.append(dict(case=case, sample=sample, status=status, result=result, evidence=file))

    config = fixed()
    manifest = read_manifest()
    public = manifest.query("dataset == 'LOL' and split == 'test'").iloc[0].to_dict()
    low = DATA / public["filename"]
    image, _ = read_image(low)
    np.testing.assert_allclose(enhance(np.array([0.25], np.float32), "gamma", 0.5), [0.5])
    np.testing.assert_array_equal(enhance(image, "gamma", 1), image)
    record("Gamma 数值", "0.25 / LOL " + public["sample_id"], "γ=0.5 得 0.5；γ=1 全图逐像素一致")
    lab = cv2.cvtColor(uint8(image), cv2.COLOR_RGB2LAB)
    result = clahe_lab(lab, config["clahe"])
    expected = cv2.createCLAHE(config["clahe"], (8, 8)).apply(lab[:, :, 0])
    np.testing.assert_array_equal(result[:, :, 0], expected)
    np.testing.assert_array_equal(result[:, :, 1:], lab[:, :, 1:])
    record("CLAHE 通道", public["sample_id"], f"clipLimit={config['clahe']}；8×8；L 与 OpenCV 相同，a、b 均逐像素一致")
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
    means = stored[stored.dataset == "LOL"].groupby("method").ssim.mean()
    summary = pd.read_csv(OUTPUT / "summary_LOL.csv").query("metric == 'ssim'").set_index("method")
    np.testing.assert_allclose(summary["mean"].sort_index(), means.sort_index(), atol=1e-10)
    assert summary.n_common.eq(15).all() and summary.n_valid.eq(15).all()
    record("汇总复核", "LOL 全部测试样本", f"四种方法 SSIM 均值复算相符，Gamma={means['gamma']:.9f}，共同数 15",
           "outputs/summary_LOL.csv")

    app.radio[0].set_value("上传图片").run()
    name = "demo.png"
    payload = low.read_bytes()
    app.file_uploader(key="inputs").set_value([(name, payload, "image/png")]).run()
    app.selectbox[0].set_value("backlight").run()
    first, first_images = run()
    assert first.psnr.isna().all() and first.ssim.isna().all() and first.niqe.notna().all()
    assert any("不适用" in m.value for m in app.markdown)
    app.slider[0].set_value(0.8)
    changed, changed_images = run()
    key = "upload/U001/gamma.png"
    first_gamma = first[first.method == "gamma"].iloc[0]
    changed_gamma = changed[changed.method == "gamma"].iloc[0]
    assert first_images[key] != changed_images[key] and first_gamma.niqe != changed_gamma.niqe
    assert json.loads(changed_gamma.parameters)["gamma"] == 0.8
    record("无参考单图与滑块", "LOL 1 临时标记为逆光（功能替代样例）",
           f"Gamma 0.5→0.8，PNG 改变，NIQE {first_gamma.niqe:.5f}→{changed_gamma.niqe:.5f}，PSNR/SSIM 显示不适用")
    # Upload a second image with a duplicate name and a corrupt PNG.
    other = (DATA / manifest.query("dataset == 'LOL' and split == 'test'").iloc[1].filename).read_bytes()
    uploader = app.file_uploader(key="inputs")
    uploader.set_value([(name, payload, "image/png"), (name, other, "image/png"),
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
    record("批量、重名、损坏文件与筛选", "U001、U002、U003",
           "Gamma=0.8；两张同名输入编号独立；损坏图保留四行失败；单图和批量 NIQE 一致；逆光筛选返回四行、四张 PNG",
           "experiments/acceptance/backlight.csv、backlight.zip、mixed_batch.csv")
    # Exercise the distributed sample files through the upload control, including the alignment decision.
    examples = ROOT / "examples"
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
    app.text_input[0].set_value(str(examples)).run()
    folder_rows, _ = run()
    assert len(folder_rows) == 8 and folder_rows.niqe.notna().all()
    record("配对上传与本地目录", "程序生成测试图 low/reference",
           "参考未确认时仅计 NIQE；确认后每行三项均有效；目录读取两张图产生八行",
           "examples/、experiments/acceptance/synthetic_pair.csv")
    phones = manifest.query("dataset == 'phone' and split == 'test'")
    if phones.empty:
        record("自摄逆光原图、五场景观察与复核", "phone",
               "尚未提供手机原图；公开替代样例仅验证界面操作", status="待补数据")
    else:
        sample = phones.iloc[0].to_dict()
        rerun, _ = evaluate(sample, config)
        saved = stored[(stored.dataset == "phone") & (stored.sample_id == sample["sample_id"])]
        np.testing.assert_allclose(pd.DataFrame(rerun)[list(METRICS)].astype(float),
                                   saved[list(METRICS)], atol=5e-5, rtol=0, equal_nan=True)
        phone_rows = stored[(stored.dataset == "phone") & (stored.scene == sample["scene"])]
        common = phone_rows.pivot(index="sample_id", columns="method", values="niqe").dropna()
        stats = pd.read_csv(OUTPUT / "summary_phone.csv")
        stats = stats[(stats.scene == sample["scene"]) & (stats.metric == "niqe")].set_index("method")
        assert stats.n_common.eq(len(common)).all()
        np.testing.assert_allclose(stats.loc[list(METHODS), "mean"], common[list(METHODS)].mean(), equal_nan=True)
        record("手机样本与场景 NIQE 复核", sample["sample_id"], f"{sample['scene']} 共同样本数 {len(common)}",
               "outputs/summary_phone.csv")
        record("自摄场景主观观察", "phone", "按场景复核噪声、颜色、高光与光晕并记入报告", status="需人工观察")
    pd.DataFrame(entries).to_csv(EXPERIMENTS / "experiment_log.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(entries)[["case", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()
