# 面向复杂光照场景的图像增强与质量评价系统

## 1. 项目目标

开发一个支持复杂光照图像增强与质量评价的系统，主要功能包括：

- 管理室内、室外、逆光、阴影和夜间图像
- 实现 Gamma、CLAHE、Retinex 三种增强算法
- 支持 PSNR、SSIM 和 NIQE 指标
- 支持单张处理和批量处理
- 支持参数调整、算法对比、结果可视化和 CSV 导出
- 分析不同增强方法在不同光照场景中的适用性

主实验比较原图基线与三种传统增强方法。Zero-DCE、Retinexformer 可作为扩展。

## 2. 推荐技术方案

| 功能 | 推荐工具 |
|---|---|
| 开发语言 | Python |
| 图像读取和处理 | OpenCV |
| 数值计算 | NumPy |
| Gamma 和 CLAHE | OpenCV |
| Retinex | NumPy、OpenCV |
| PSNR 和 SSIM | scikit-image |
| NIQE | pyiqa |
| 深度学习模型 | PyTorch |
| 用户界面 | Streamlit |
| 表格处理 | pandas |
| 可视化 | Matplotlib、Plotly |

推荐技术栈如下：

```text
Python + OpenCV + NumPy + scikit-image + pyiqa + Streamlit
```

不需要完全从零构建框架，也没有强制要求使用某个大型开源框架。建议自主实现基础算法和系统流程，调用成熟库完成底层计算。

## 3. 项目目录

```text
light_enhancement/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── raw/
│   │   ├── indoor/
│   │   ├── outdoor/
│   │   ├── backlight/
│   │   ├── shadow/
│   │   └── night/
│   ├── public/             # 公开数据集，保留发布方的样本编号和划分
│   ├── reference/          # 可选的自摄配对参考图
│   ├── processed/
│   └── metadata.csv
├── algorithms/
│   ├── gamma.py
│   ├── clahe.py
│   └── retinex.py
├── evaluation/
│   ├── metrics.py
│   └── batch_evaluate.py
├── outputs/
│   ├── enhanced/
│   ├── figures/
│   └── results.csv
├── experiments/
│   └── experiment_log.csv
└── report/
```

## 4. 环境配置

### 4.1 创建虚拟环境

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

### 4.2 安装依赖

创建 `requirements.txt`：

```text
opencv-python
numpy
pandas
scikit-image
streamlit
matplotlib
Pillow
torch
torchvision
pyiqa
```

执行安装：

```powershell
pip install -r requirements.txt
```

### 4.3 启动系统

```powershell
streamlit run app.py
```

## 5. 手机数据采集方案

### 5.1 场景分类

建议采集以下五类场景：

- 室内正常光照
- 室外正常光照
- 逆光
- 局部阴影
- 夜间低照度

每张图用 `scene` 标一个主场景，用 `lighting` 记录次要光照特征。例如夜间路灯下的人像，若主要问题是主体背对光源、脸部偏暗，标为 `backlight`，在 `lighting` 记 `night_streetlight`。若整幅画面照度低，标为 `night`。室内、室外正常光两组用于观察增强后是否过亮或偏色。

### 5.2 数据数量

| 场景 | 建议数量 |
|---|---:|
| 室内 | 40 张 |
| 室外 | 40 张 |
| 逆光 | 40 张 |
| 局部阴影 | 40 张 |
| 夜间 | 40 张 |
| 总计 | 200 张 |

课程建议自建数据不少于 200 张、覆盖至少 4 类光照场景。上表为采集目标。实际从小组手机照片 231 张中排除 3 份近重复转存图，保留 228 张，按室内、室外、逆光、局部阴影和夜间分别为 14、98、46、45、25 张。按场景分别汇报。公开数据、自摄参考图和合成样本单独计数。

### 5.3 拍摄要求

- 使用手机原相机
- 关闭美颜和滤镜
- 保留原始照片
- 尽量拍摄不同内容
- 不使用连续截图替代拍摄
- 不在拍摄后手动调亮或调色
- 逆光场景中让光源位于主体后方
- 阴影场景中保留明显亮暗区域
- 夜间场景使用普通低照度环境

### 5.4 文件命名

```text
indoor_001.jpg
outdoor_001.jpg
backlight_001.jpg
shadow_001.jpg
night_001.jpg
```

原始中文目录与文件名保留在独立数据包中。以 `自建数据/分类清单.csv` 为来源，按编号检查原色缩略图、复核感知哈希距离 ≤14 的候选对，在 `data/phone_review.csv` 记录主标签、分组、方向和排除理由。`evaluation.prepare_phone` 生成英文标准名的原文件副本、源文件映射和手机清单。完整照片、下载归档、全量输出与交付包由 Git 忽略，仓库保留选例、清单和统计。

### 5.5 样本清单与数据划分

`data/metadata.csv` 每行对应一张输入图。用 `dataset` 和 `sample_id` 共同定位样本，输入图与参考图通过同一行配对。路径相对于 `data/`。下面的文件名和编号仅示意字段用法。

```csv
dataset,sample_id,filename,reference_path,scene,location,lighting,phone,group_id,split
phone,backlight_001,raw/backlight/backlight_001.jpg,,backlight,street,night_streetlight,phone_A,street_session_01,tune
phone,night_001,raw/night/night_001.jpg,,night,road,low_light,phone_B,road_session_02,test
LOL,pair_001,public/LOL/test/low/001.png,public/LOL/test/high/001.png,,,,,pair_001,test
```

- **自建数据**按主场景划出调参集（`tune`）和测试集（`test`），每类可按约 1∶4 分配。同一拍摄序列、同一主体的近似构图及其衍生图使用同一 `group_id`，整组分到同一集合。记录每类实际张数。
- **公开数据**使用有对齐低光图和正常曝光图的公开数据集，本方案选用 LOL。沿用官方测试划分，从官方训练部分取样用于调参。按原始编号填写实际路径，在划分说明中记录版本、来源、样本编号和各集合数量。[LOL 作者项目页](https://daooshee.github.io/BMVC2018website/)
- 自建 123 个拍摄组按组号排序，种子 2026 洗牌，整组能满足各场景剩余调参配额时纳入 tune，得到 46 张调参、182 张测试。划分细节见[数据划分说明](light_enhancement/data/数据划分说明.md)。正式实验按 `split=test` 取样，每种方法读取同一份清单。

## 6. 图像预处理

1. 保留原始文件。检查图像能否解码、方向是否正确、是否重复。复核全黑或严重过曝的照片，保留属于场景本身的暗部和高光，记录确实无法使用的样本及原因。
2. 按 EXIF 校正方向，清单中另有 `rotation_ccw` 时再按所列角度逆时针旋转，统一为 RGB。长边超过 1024 像素时，等比例缩至 1024 像素，使用 OpenCV 的 `INTER_AREA`。登记校正后尺寸与处理后尺寸。
3. 对配对样本核对编号、内容和空间对齐，输入图与参考图使用相同的几何变换。尺寸或内容无法对应时记录原因，跳过该对的有参考评价。
4. 将预处理后的 RGB 图转换为 `float32`、值域 `[0,1]`。这幅图既是三种算法的共同输入，也是结果表里的“原图”（`method=original`）。所有指标在内存中对基线或算法输出评分。需要缓存或导出对照图时使用 PNG，评分完成后再编码。

## 7. 三种增强算法

### 7.1 Gamma 校正

对归一化 RGB 的每个分量计算 `y = x**gamma`。候选 `gamma` 为 0.5、0.8、1.2、1.5。此定义下，小于 1 提亮中间灰度，大于 1 压暗中间灰度。

**验收**　给三个分量均为 0.25 的像素设置 `gamma=0.5`，浮点输出应约为 0.5。设置 `gamma=1` 后，整图与输入逐像素一致（允许浮点舍入误差）。

### 7.2 CLAHE

将 RGB 转成 8 位 CIELAB 表示，在 L 通道调用 `cv2.createCLAHE`，候选 `clipLimit` 为 1.5、2.0、3.0，固定 `tileGridSize=(8, 8)`，表示横、纵各分 8 块。保留输入的 a、b 通道，合并后转回 RGB 并归一化。[OpenCV CLAHE 参数说明](https://docs.opencv.org/4.x/d6/dc7/group__imgproc__hist.html)

**验收**　用含局部阴影的彩色样例核对，合并前的 L 与同参数下 OpenCV 的 CLAHE 输出一致，a、b 与输入的对应通道逐像素一致。记录最终选用的裁剪阈值和网格大小。

### 7.3 单尺度 Retinex

在亮度通道估计光照。将归一化 RGB 转为浮点 YCrCb，用亮度 `Y` 计算以下两项，`sigma` 的单位为预处理图上的像素，候选值为 15、30、80。

```text
L = GaussianBlur(Y, sigma)
R = log(Y + 1e-6) - log(L + 1e-6)
```

高斯核大小由 `sigma` 决定（OpenCV 传入 `ksize=(0, 0)`）。取整幅图 `R` 的第 1 和第 99 百分位为下、上界，线性映射到 `[0,1]` 并截断，得到新亮度。两界之差小于等于 `1e-6` 时沿用原亮度。将新亮度与原 Cr、Cb 合并，转回 RGB 并截断到 `[0,1]`。在实验记录中写明亮度通道、`sigma` 和百分位映射。[单尺度 Retinex 原理](https://ntrs.nasa.gov/api/citations/20040110411/downloads/20040110411.pdf)

**验收**　输入均匀灰图时，亮度近似恒定，算法应返回原亮度，输出各通道为有限值。再用含明暗交界的公开样例检查实际增强效果，记录边缘有无光晕。

## 8. 评价指标

| 指标 | 对哪些图计算 | 实现与解释 |
|---|---|---|
| PSNR ↑（dB）、SSIM ↑ | 有对齐参考图的原图基线及三种输出，分别与同一参考图比较 | 在同尺寸 RGB 浮点图上使用 scikit-image，两项均显式设 `data_range=1.0`，SSIM 设 `channel_axis=-1`。数值越高，表示在相应指标下越接近参考图。 |
| NIQE ↓ | 两套数据的原图基线及三种输出 | 使用同一版本 pyiqa 的 `niqe`。向模型传入 RGB、`[0,1]`、形状为 `(1,3,H,W)` 的张量。分数越低表示越接近其自然图像统计模型，结合第 11 节的局部细节判断增强效果。 |

没有有效参考图时，界面在 PSNR、SSIM 位置显示“不适用”，CSV 对应字段留空。若指标计算失败，单独标记指标和原因，其余有效分数照常保存。可另记亮度均值、亮度标准差、饱和度和增强耗时。增强耗时仅计从预处理图进入算法到得到 RGB 输出的时间。[scikit-image 指标文档](https://scikit-image.org/docs/stable/api/skimage.metrics.html) · [pyiqa 输入示例](https://iqa-pytorch.readthedocs.io/en/latest/examples.html)

## 9. 系统界面设计

### 9.1 图片上传区域

支持：

- 单张图片上传
- 多张图片上传
- 手工设置主场景，按标签筛选图片和结果。课程如要求自动识别，需另行确认分类验收口径。
- 参考图像上传

### 9.2 算法设置区域

支持：

- Gamma、CLAHE、Retinex 选择
- 参数滑块
- 执行增强按钮

### 9.3 结果展示区域

显示：

- 同一张图的原图基线、Gamma、CLAHE 和 Retinex 结果并排显示，每列标注算法、参数及对应分数
- NIQE
- PSNR
- SSIM
- 平均亮度
- 对比度
- 运行时间

### 9.4 批量评价区域

支持：

- 选择数据目录
- 批量执行算法
- 显示结果表格
- 按当前数据集和场景筛选导出逐图 CSV
- 下载增强图像

## 10. 异常处理

| 异常情况 | 处理方式 |
|---|---|
| 图片无法读取 | 显示错误并跳过 |
| 格式不支持 | 提示使用 JPG、PNG 或 JPEG |
| 参考图缺失或未对齐 | 保留 NIQE，按第 8 节标记 PSNR、SSIM，并说明原因 |
| 图片过大 | 自动缩放 |
| 参数超出范围 | 限制参数范围 |
| 上传文件重名 | 分配唯一的样本编号，并保留文件名与样本编号的对应关系 |
| 单张处理失败 | 记录错误并继续批量处理 |

## 11. 实验设计

### 11.1 选取参数并固定配置

在公开调参集上运行第 7 节列出的候选配置。在各候选配置共有的有效样本上，每种算法选平均 SSIM 最高的配置，同分时选平均 PSNR 较高者。用自摄调参图检查噪声、偏色和过曝，在实验记录中说明观察结果。保存三种算法的最终参数、预处理设置、指标库版本和调参样本编号。两组主实验共用这三套固定配置。界面上临时调整的参数只用于交互演示。

### 11.2 两组主实验

| 实验 | 样本与对照 | 输出和解读 |
|---|---|---|
| 公开配对测试 | 在 LOL 官方测试划分上，逐对读取低光输入与正常曝光参考。比较原图基线、Gamma、CLAHE、Retinex。 | 每张输入产生四行结果，记录 PSNR、SSIM 和 NIQE。汇总各方法平均分，与原图基线比较。 |
| 自建手机测试 | 在自建 `test` 集上运行同样四种处理，按五类主场景分别统计。 | 对每张图记录 NIQE。按场景计算各方法相对同图原图的变化 `NIQE(增强) − NIQE(原图)`，负值表示该指标改善。结合局部对照图解释。 |

如开展合成退化实验，可对正常图模拟低照或阴影，增强后与原正常图比较。合成样本继承源图划分，单列实验结果。公开测试与自建测试各自出表。

### 11.3 逐图记录、汇总与案例

- `outputs/results.csv` 保存逐图明细，每次正式实验中每个数据集、样本、方法对应一行。列出 `dataset, sample_id, scene, split, method, parameters, reference_path, psnr, ssim, niqe, runtime_ms, output_path, status, reason`。错误或缺参照时保留该行，写明受影响的指标和原因。
- 每张汇总表列出测试样本总数、各方法有效数和参与比较的共同样本数。对每个指标，取四种处理均有有效分数的同一批样本，再计算均值及相对原图的变化。共同样本数为零时标为“不适用”。按数据集分表，自建数据再按场景分组。
- 每个自建场景选 2 至 3 张，注明样本编号。用相同大小、相同位置的局部裁剪并排展示原图与三种增强图，分析暗部纹理、高光、噪声、颜色和光晕。至少讨论一个有明显副作用或改善有限的案例，说明它是否与该场景的平均指标一致。
- 若做算法改进，使用相同测试清单和指标与原算法比较，记录具体改动及改善或退化的场景。

## 12. 系统与实验验收

用下列样例实际操作，并在实验记录中填写输入编号、参数、实际结果及导出文件位置。

| 用例 | 操作 | 通过条件 |
|---|---|---|
| 单图比较与参数交互 | 上传一张无参考的自摄逆光图，设置场景，运行三种方法，再改变 Gamma 滑块。 | 四列图片及 NIQE 对应同一输入。Gamma 列的参数、图像和分数随重新计算更新，PSNR、SSIM 显示“不适用”。 |
| 配对评价 | 载入一组对齐的公开样本。另取同一张有纹理的图同时作输入和参考，查看原图基线。 | 公开样本四行结果关联同一参考图。相同图的基线 SSIM 约为 1、PSNR 为正无穷，可识别为完全一致。 |
| 批量处理、筛选和导出 | 混合导入两种场景的正常样本及一个损坏文件。用与单图相同的参数运行，按逆光筛选后导出 CSV 和增强图。 | 损坏文件有失败记录，其余样本完成。导出只含所选范围，同图同参的批量与单图分数在显示精度内一致，图、参数与表中编号可对应。 |
| 实验复核 | 在两组主实验中各抽一张图，按清单与固定参数重算，再按逐图 CSV 复算一个分组均值。 | 抽查样本的参考图、分数与记录一致。汇总表的有效数、共同样本数和均值可从 CSV 复现。 |

## 13. GPU 要求

不必须使用 GPU。

CPU 可以完成：

- 图片读取和预处理
- Gamma
- CLAHE
- Retinex
- PSNR
- SSIM
- NIQE
- 批量处理
- Streamlit 系统运行

GPU 主要用于：

- 训练 Zero-DCE
- 训练 Retinexformer
- 大规模深度模型推理
- 高分辨率图像处理

建议不训练深度模型。先完成三种传统算法，Zero-DCE 和 Retinexformer 只作为可选扩展。

PyTorch 可以自动选择设备：

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("当前设备：", device)
```

没有 GPU 时，系统仍然可以在普通笔记本电脑上运行。

## 14. 开源代码使用原则

使用开源项目时，应记录：

- 项目名称
- GitHub 地址
- 作者
- 使用版本
- 开源许可证
- 使用和修改的内容

建议自行实现：

- 数据管理
- Gamma
- CLAHE
- Retinex
- 指标统一调用
- 批量处理
- Streamlit 系统
- 结果导出

可以参考或调用：

- Zero-DCE
- Retinexformer
- PyTorch
- pyiqa
- scikit-image

报告中注明公开数据集的作者、版本、原始发布页、引用方式、实际使用的测试编号与授权条件。随项目提供符合授权的测试样例，其余数据给出获取方式和划分清单。说明哪些算法步骤由小组编写、哪些调用现有库。

## 15. 最终交付清单

- [ ] Python 源代码
- [ ] Streamlit 可运行系统
- [ ] 手机采集数据、公开数据获取方式、可复测的配对和无参考测试样例
- [ ] `metadata.csv`
- [ ] 数据划分说明
- [ ] 三种算法实现
- [ ] 增强结果图
- [ ] PSNR、SSIM、NIQE 结果
- [ ] 实验记录、固定参数和第 12 节验收结果
- [ ] 逐图结果 CSV、公开测试汇总表和自建测试分场景汇总表
- [ ] 答辩 PPT
- [ ] 项目实施报告
- [ ] 使用说明
- [ ] 公开数据集、开源代码、参考文献及相应授权说明
