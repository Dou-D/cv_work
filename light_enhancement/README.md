# 复杂光照图像增强与质量评价系统

## 启动

解压《系统与实验报告.zip》，在解压目录的 `light_enhancement` 下打开 PowerShell。内附五张手机测试图、合成配对图、两套实验的明细和汇总、统计图、案例与[项目实施报告](report/项目实施报告.md)。快速演示只需安装环境。全量复测另需自建数据包和 LOL-v1。

已有 cv-enhance 环境时执行以下命令，浏览器打开终端显示的本机地址。当前项目实测 Python 3.11.18，Windows 本机的解释器为 `D:/miniconda3/envs/cv-enhance/python.exe`。

```powershell
conda activate cv-enhance
python -m streamlit run app.py
```

首次在 Windows NVIDIA 环境安装时执行以下命令，然后启动系统。

```powershell
conda create -n cv-enhance python=3.11 pip -y
conda activate cv-enhance
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchvision==0.25.0
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

CPU 机器可将 PyTorch 索引最后的 `cu128` 改为 `cpu`。首次创建 NIQE 模型会获取官方统计参数；如果首次获取失败，逐图表会记录 NIQE 失败原因。设备由 PyTorch 自动选择。[PyTorch 安装索引](https://pytorch.org/get-started/previous-versions/) · [清华 PyPI 镜像](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/)

## 界面使用

1. **快速演示**。未放置 LOL 时系统打开“本地目录”并填入 `examples/phone`。点击“执行增强与评价”，五张图片默认得到 20 行结果。按“逆光”筛选四行，打开下载的 ZIP，可用 CSV 中的 output_path 对照文件。全量数据就绪时可在“实验清单”中选 LOL 编号 1，或选 phone 和场景查看真实测试样本。
2. **上传图片**支持单张、多张及同名图片。每张可以独立设置主场景和参考图。核对相同主体、机位、构图后勾选“已核对参考图的内容和空间对齐”。可使用 `examples/low.png` 与 `examples/reference.png` 复测，也可仅上传 low 测试无参考模式。这两张为程序生成的功能测试图。
3. 在侧栏选择算法，修改参数后重新执行。默认方法为固定 Gamma、CLAHE、Retinex。额外勾选“自适应 Gamma”、Zero-DCE 或 Retinexformer 后每张图多一列。深度模型首次运行时加载本地官方预训练权重，参数、样本编号、分数和输出图一一对应。Gamma 滑块只影响固定方法，归一化亮度的标准差表示对比度，耗时仅计增强算子。
4. **本地目录**支持从运行 Streamlit 的电脑批量读图，递归扫描 JPG、JPEG、PNG。按最近的匹配目录名归类，支持 indoor、outdoor、backlight、shadow、night 及室内正常光照、室外正常光照、逆光、局部阴影、夜间低照度。未匹配时沿用默认标签。自建数据中有 3 张另需方向校正，请用实验清单重现正式结果。配对批量使用实验清单或上传模式。
5. 对最近一次运行按数据集和场景筛选。CSV 与 ZIP 使用相同筛选范围，CSV 的 output_path 与 ZIP 内路径对应。无有效参考时 PSNR、SSIM 留空，原因见 reason。完全一致时 PSNR 显示 ∞。

## 重现实验

将《自建数据.zip》解压到与系统包相同的目录。按[划分说明](data/数据划分说明.md)从作者发布页下载 LOL-v1。检查相对路径如下。

```text
系统与实验报告解压目录/
├─ light_enhancement/app.py
├─ 自建数据/分类清单.csv
├─ 自建数据/室内正常光照/…
├─ LOL-v1/our485/low/…
├─ LOL-v1/our485/high/…
├─ LOL-v1/eval15/low/…
└─ LOL-v1/eval15/high/…
```

在 `light_enhancement`、已激活的环境中依次运行。

```powershell
python -m evaluation.prepare_phone
python -m evaluation.batch_evaluate manifest
python -m evaluation.inspect_data
python -m evaluation.batch_evaluate tune
python -m evaluation.gamma_study tune
```

前两步生成 228 张标准名副本及包含 273 个输入的清单。核对 45 对公开图、手机分组和 `experiments/data_review.csv`。公开调参为 30 对 × 10 个候选配置。手机检查为 46 张 × 5 列，检查 `data/processed/tune_1.jpg` 至 `tune_6.jpg` 的亮度、噪声和颜色。沿用随附配置复测时可跳过两条 tune 命令。

```powershell
python -m evaluation.batch_evaluate test
python -m evaluation.gamma_study test
python -m evaluation.figures
python -m evaluation.acceptance
```

主实验固定使用 15 对 LOL 测试图和 182 张手机测试图，生成 788 行。改进对照复用固定 Gamma 输出，另算自适应 Gamma，合计 394 行。场景汇总按每个指标的共同有效图像计算，主实验 delta 相对原图，改进实验 delta 相对固定 Gamma。手机无参考状态为 no_reference，PSNR/SSIM 留空。

制图使用中文字体，支持微软雅黑、黑体或 Noto Sans CJK SC。案例中心与样例编号对应本次冻结的清单。验收会检查全量输出文件、逐图记录、分组统计和 Streamlit 交互。首次 NIQE 加载需要模型统计参数，可通过终端的下载提示检查网络。正式批处理覆盖同名结果，耗时随硬件和负载变化。正式逐图 CSV 的 output_path 指向复算时写入的 `outputs/enhanced/`，完整 PNG 可按上述流程重建。界面下载与正式结果相互独立。

### 深度模型扩展实验

先将两个官方预训练权重放入以下位置。权重来源、SHA256 和许可证见[模型说明](models/README.md)。

```text
light_enhancement/models/zero_dce/Epoch99.pth
light_enhancement/models/retinexformer/LOL_v1.pth
```

本项目使用官方权重进行推理，不进行本地训练。Retinexformer 使用 LOL-v1 配置 `n_feat=40`、`stage=1`、`num_blocks=[1,2,2]`，关闭 `GT_mean` 和 `self_ensemble`。在 `light_enhancement` 目录运行：

```powershell
python -m evaluation.extended_evaluate test
python -m evaluation.deep_acceptance
```

扩展实验沿用同一份 `metadata.csv`、预处理和评分流程，比较原图、Gamma、CLAHE、Retinex、Zero-DCE 和 Retinexformer。LOL-v1 计算 PSNR、SSIM、NIQE，手机数据没有对齐参考，只计算 NIQE、亮度、对比度、高亮像素比例和耗时。扩展结果默认写入被 Git 忽略的 `outputs/results_extended.csv`、`outputs/summary_extended_LOL.csv`、`outputs/summary_extended_phone.csv`、`outputs/deep_model_detail.csv`、`outputs/deep_model_config.json`、`outputs/deep_acceptance.json` 和 `outputs/figures_extended/`。

## 交付物

| 内容 | 位置 |
|---|---|
| 原始配对与分组、数据来源 | [metadata.csv](data/metadata.csv)、[数据划分说明](data/数据划分说明.md) |
| 算法与评分 | [算法](algorithms/__init__.py)、[指标](evaluation/metrics.py)、[逐图流程](pipeline.py) |
| 调参记录 | [候选配置比较](experiments/tuning.csv)、[逐图调参分数](experiments/tuning_detail.csv)、[固定配置和版本](experiments/fixed_config.json) |
| 手机调参与来源 | [46 张检查结果](experiments/phone_tuning.csv)、[源文件映射](data/phone_mapping.csv)、[复核记录](data/phone_review.csv) |
| 改进对照 | [自适应配置](experiments/adaptive_config.json)、[详细记录](outputs/gamma_detail.csv)、[汇总](outputs/gamma_summary.csv) |
| 正式实验 | [逐图表](outputs/results.csv)、[LOL 汇总](outputs/summary_LOL.csv)、[手机分场景统计](outputs/summary_phone.csv)、[局部图](outputs/figures/) |
| 深度模型扩展实验 | [扩展脚本](evaluation/extended_evaluate.py)、[深度模型验收](evaluation/deep_acceptance.py)、[模型说明](models/README.md) |
| 系统验收 | [实验记录](experiments/experiment_log.csv)、[筛选导出样例](experiments/acceptance/) |
| 报告 | [项目实施报告](report/项目实施报告.md) |
| 答辩 | [答辩 PPT](report/答辩.pptx)，演讲者备注含两位成员的讲稿与资料来源 |
