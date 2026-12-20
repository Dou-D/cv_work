# 深度模型权重

本目录只保存本地推理所需的预训练权重，`.pth` 文件已加入 Git 忽略规则。

## Zero-DCE

- 文件：`zero_dce/Epoch99.pth`。
- 来源：Zero-DCE 官方仓库中的 `Zero-DCE_code/snapshots/Epoch99.pth`。
- 官方仓库：https://github.com/Li-Chongyi/Zero-DCE。
- SHA256：`A4395ACB874F320375D9704997CEF874EAAAAA26A1777CEB29A92B70F74C3612`。
- 许可：官方仓库说明该实现仅供学术研究使用，遵循 Attribution-NonCommercial 4.0 International License。

## Retinexformer

- 文件：`retinexformer/LOL_v1.pth`。
- 来源：作者维护的 `CaiYuanhao/Retinexformer` 模型仓库中的 `LOL_v1.pth`。
- 官方代码：https://github.com/caiyuanhao1998/Retinexformer。
- 模型仓库：https://huggingface.co/CaiYuanhao/Retinexformer。
- SHA256：`9B4810DC51322FAB70BE8658EE0AD1DF64A54AA814497B7849767BAA2FF32CD1`。
- 配置：`n_feat=40`、`stage=1`、`num_blocks=[1,2,2]`，对应官方 LOL-v1 配置。
- 推理设置：关闭 `GT_mean`，关闭 `self_ensemble`。
- 许可：官方代码仓库使用 MIT License。

如果权重缺失，传统算法仍可运行，选择深度模型时系统会给出明确的文件路径错误。
