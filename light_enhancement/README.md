# 复杂光照图像增强与质量评价系统

## 启动

在 PowerShell 运行以下命令。本机已有 cv-enhance 环境和 NIQE 统计参数。

```powershell
. 'D:\miniconda3\shell\condabin\conda-hook.ps1'
conda activate cv-enhance
Set-Location 'D:\project\计算机视觉课程项目\计算机视觉课程实践作业\light_enhancement'
python -m streamlit run app.py
```

从浏览器打开终端显示的本机地址。新机器可先创建同名环境，安装实测版本。下面是 Windows NVIDIA 环境使用的命令。

```powershell
conda create -n cv-enhance python=3.11 pip -y
conda activate cv-enhance
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0 torchvision==0.25.0
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

CPU 机器可将 PyTorch 索引最后的 `cu128` 改为 `cpu`。首次创建 NIQE 模型会获取官方统计参数；如果首次获取失败，逐图表会记录 NIQE 失败原因。设备由 PyTorch 自动选择。[PyTorch 安装索引](https://pytorch.org/get-started/previous-versions/) · [清华 PyPI 镜像](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/)

## 界面使用

1. **实验清单**中选择 LOL 和编号 1，点击“执行增强与评价”。查看原图、Gamma、CLAHE、Retinex 四列及三项分数。
2. **上传图片**支持单张、多张及同名图片。每张可以独立设置主场景和参考图。核对相同主体、机位、构图后勾选“已核对参考图的内容和空间对齐”。可使用 `examples/low.png` 与 `examples/reference.png` 复测，也可仅上传 low 测试无参考模式。这两张为程序生成的功能测试图。
3. 在侧栏选择算法，修改参数后重新执行。下方按最近一次运行显示。参数、样本编号、分数和输出图一一对应，归一化亮度的标准差表示对比度，耗时仅计增强算子。
4. **本地目录**支持从运行 Streamlit 的电脑批量读图，递归扫描 JPG、JPEG、PNG。子目录名为主场景英文标签时自动沿用标签，其他文件使用所选默认场景。配对批量使用实验清单或上传模式。
5. 对最近一次运行按数据集和场景筛选。CSV 与 ZIP 使用相同筛选范围，CSV 的 output_path 与 ZIP 内路径对应。无有效参考时 PSNR、SSIM 留空，原因见 reason。完全一致时 PSNR 显示 ∞。

## 重现实验

在本目录、已激活的环境中运行。相同数据和设置可复算分数，运行时间随硬件负载变化。

```powershell
python -m evaluation.batch_evaluate all
python -m evaluation.inspect_data
python -m evaluation.acceptance
```

已有固定参数且只需补入手机测试集时，按[数据划分说明](data/数据划分说明.md)填写 phone.csv，再执行：

```powershell
python -m evaluation.batch_evaluate manifest
python -m evaluation.inspect_data
python -m evaluation.batch_evaluate test
```

正式实验可重复运行，会更新同名表格。每次通过 results.csv 查找该次有效输出。界面运行使用会话内的图片，不会写入正式结果表。分场景汇总含测试总数、有效数、共同数和相对原图的均值变化。共同数为 0 时均值与变化为空。

## 交付物

| 内容 | 位置 |
|---|---|
| 原始配对与分组、数据来源 | [metadata.csv](data/metadata.csv)、[数据划分说明](data/数据划分说明.md) |
| 算法与评分 | [算法](algorithms/__init__.py)、[指标](evaluation/metrics.py)、[逐图流程](pipeline.py) |
| 调参记录 | [候选配置比较](experiments/tuning.csv)、[逐图调参分数](experiments/tuning_detail.csv)、[固定配置和版本](experiments/fixed_config.json) |
| 正式实验 | [逐图表](outputs/results.csv)、[LOL 汇总](outputs/summary_LOL.csv)、[手机分场景统计](outputs/summary_phone.csv)、[局部图](outputs/figures/) |
| 系统验收 | [实验记录](experiments/experiment_log.csv)、[筛选导出样例](experiments/acceptance/) |
| 报告与答辩 | [项目实施报告](report/项目实施报告.md)、[答辩 PPT](report/答辩.pptx) |
