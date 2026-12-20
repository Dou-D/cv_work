import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st

from algorithms import METHODS
from dataset import DATA, EXTENSIONS, ROOT, SCENES, read_manifest
from evaluation.batch_evaluate import fixed
from pipeline import evaluate, export_zip

NAMES = {
    "original": "原图",
    "gamma": "Gamma",
    "clahe": "CLAHE",
    "retinex": "Retinex",
    "adaptive_gamma": "自适应 Gamma",
    "zero_dce": "Zero-DCE",
    "retinexformer": "Retinexformer",
}
SCENE_NAMES = {"": "未标注", "indoor": "室内", "outdoor": "室外", "backlight": "逆光", "shadow": "局部阴影", "night": "夜间"}
FOLDER_SCENES = {scene: scene for scene in SCENES}
FOLDER_SCENES.update({SCENE_NAMES[scene]: scene for scene in SCENES})
FOLDER_SCENES.update({"室内正常光照": "indoor", "室外正常光照": "outdoor", "夜间低照度": "night", "阴影": "shadow"})
st.set_page_config(page_title="图像增强与质量评价", layout="wide")
st.title("图像增强与质量评价")
manifest = read_manifest()
public_files = manifest.query("dataset == 'LOL' and split == 'test'").filename
public_ready = not public_files.empty and (DATA / public_files.iloc[0]).is_file()
mode = st.radio("输入来源", ["实验清单", "上传图片", "本地目录"], index=0 if public_ready else 2, horizontal=True)
jobs = []
if mode == "实验清单":
    ds = st.selectbox("数据集", manifest.dataset.unique())
    subset = manifest[(manifest.dataset == ds) & (manifest.split == "test")]
    scenes = st.multiselect("主场景", list(subset.scene.unique()), default=list(subset.scene.unique()),
                            format_func=SCENE_NAMES.get)
    subset = subset[subset.scene.isin(scenes)]
    ids = st.multiselect("测试样本编号", list(subset.sample_id), default=list(subset.sample_id.head(1)))
    jobs = [(sample, {}) for sample in subset[subset.sample_id.isin(ids)].to_dict("records")]
elif mode == "上传图片":
    files = st.file_uploader("输入图像（可多选）", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="inputs")
    for i, file in enumerate(files, 1):
        sid = f"U{i:03d}"
        with st.expander(f"{sid}　{file.name}", expanded=len(files) == 1):
            scene = st.selectbox("主场景", ["", *SCENES], key="scene_" + file.file_id, format_func=SCENE_NAMES.get)
            ref = st.file_uploader("对应参考图", type=["jpg", "jpeg", "png"], key="ref_" + file.file_id)
            aligned = st.checkbox("已核对参考图的内容和空间对齐", key="ok_" + file.file_id) if ref else True
        sample = dict(dataset="upload", sample_id=sid, filename=file.name, scene=scene, split="demo",
                      reference_path=ref.name if ref else "")
        jobs.append((sample, dict(source=file.getvalue(), reference=ref.getvalue() if ref else None, aligned=aligned)))
else:
    location = st.text_input("输入目录", value="" if public_ready else str(ROOT / "examples" / "phone"),
                             placeholder="例如 D:/photos")
    fallback = st.selectbox("默认主场景", ["", *SCENES], format_func=SCENE_NAMES.get)
    if location:
        folder = Path(location).expanduser()
        if folder.is_dir():
            paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
            for i, path in enumerate(paths, 1):
                rel = path.relative_to(folder)
                folders = (part.lower() for part in reversed(rel.parts[:-1]))
                scene = next((FOLDER_SCENES[part] for part in folders if part in FOLDER_SCENES), fallback)
                sample = dict(dataset="directory", sample_id=f"D{i:04d}", filename=rel.as_posix(), scene=scene, split="demo")
                jobs.append((sample, dict(source=path)))
            st.caption(f"找到 {len(jobs)} 张图片。目录模式按子目录名识别主场景。")
        else:
            st.error("目录不存在")

cfg = fixed()
with st.sidebar:
    st.header("算法设置")
    methods = st.multiselect(
        "增强方法",
        [*METHODS[1:], "adaptive_gamma", "zero_dce", "retinexformer"],
        default=list(METHODS[1:]),
        format_func=NAMES.get,
    )
    cfg["gamma"] = st.slider("Gamma 指数", 0.5, 1.5, float(cfg["gamma"]), 0.05)
    cfg["clahe"] = st.slider("CLAHE 裁剪阈值", 1.5, 3.0, float(cfg["clahe"]), 0.1)
    cfg["retinex"] = st.slider("Retinex 尺度（像素）", 15, 80, int(cfg["retinex"]))
    st.caption("深度模型首次运行时会加载本地官方预训练权重。")
if st.button("执行增强与评价", disabled=not jobs, type="primary"):
    rows, blobs = [], {}
    with st.spinner("正在增强图像并计算指标"):
        for sample, inputs in jobs:
            batch, images = evaluate(sample, cfg, methods=["original", *methods], **inputs)
            rows.extend(batch)
            blobs.update(images)
    st.session_state["last_run"] = pd.DataFrame(rows), blobs

def number(x, places=3):
    if pd.isna(x):
        return "不适用"
    return "∞（完全一致）" if math.isinf(x) else f"{x:.{places}f}"

if "last_run" in st.session_state:
    table, images = st.session_state["last_run"]
    st.header("最近一次运行结果")
    d = st.selectbox("筛选数据集", list(table.dataset.unique()))
    view = table[table.dataset == d]
    selected = st.multiselect("筛选主场景", list(view.scene.unique()), default=list(view.scene.unique()),
                              format_func=SCENE_NAMES.get, key="result_scenes_" + d)
    view = view[view.scene.isin(selected)]
    if not view.empty:
        sid = st.selectbox("查看样本", list(view.sample_id.unique()))
        group = view[view.sample_id == sid]
        for col, row in zip(st.columns(len(group)), group.itertuples()):
            with col:
                st.subheader(NAMES[row.method])
                if row.output_path in images:
                    st.image(images[row.output_path], width="stretch")
                if row.method == "adaptive_gamma" and row.output_path:
                    params = json.loads(row.parameters)
                    st.caption(f"输入均值 {params['mean']:.4f}　目标 {params['target']}　γ {params['gamma']:.4f}")
                else:
                    st.caption(row.parameters)
                st.write(f"PSNR　{number(row.psnr)}　|　SSIM　{number(row.ssim)}")
                st.write(f"NIQE　{number(row.niqe)}")
                st.caption(f"亮度 {number(row.brightness)}　对比度 {number(row.contrast)}　耗时 {number(row.runtime_ms, 2)} ms")
                if row.reason:
                    st.caption(row.reason)
        st.dataframe(view, hide_index=True)
        st.download_button("导出筛选结果 CSV", view.to_csv(index=False).encode("utf-8-sig"), "results.csv", "text/csv")
        st.download_button("下载筛选图像 ZIP", export_zip(view, images), "enhanced.zip", "application/zip")
