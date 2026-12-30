# 25 个叶型的 CFD 场

[English](README.en.md) · 中文

[Release 附件](https://github.com/LokimuKH19/Pump_Blade_Optimization_PINN_Framework/releases/tag/pump-harness-v1.0.0) 共 25 个独立 ZIP，合计 977,104,073 字节。每包包括同一叶型的参数、绝对速度与压力场、工况、原生水力性能、壁面几何与力、壁面积分核验记录。原始 CSV 和 NPZ 保持逐字节一致。JSON 中的本机绝对路径已去除，路径所指的求解器重启文件保留在原工作站。

在 program 目录执行下列命令。第一条用于开发集，第二条只下载指定算例，第三条包括保留测试集，第四条从本地 ZIP 文件夹导入。

```powershell
py -3.11 fetch_data.py
py -3.11 fetch_data.py --case TR01
py -3.11 fetch_data.py --all
py -3.11 fetch_data.py --from-dir .\archives
```

导入器按 [manifest.json](manifest.json) 检查 ZIP、CSV、NPZ 及 JSON 摘要，校验通过后移至 program/work/fields。重复执行会复核已有文件。TR01–16 用于训练，TR17–20 用于内部验证。TE01–05 仅在方案冻结后用于最终评估。数据下载不会启动仿真或训练。完整解压建议预留 3 GiB，训练缓存和检查点另计。

`wall_faces.npz` 的叶片和旋转轮毂用于合计压力矩、黏性矩。静止机匣排除在驱动转矩之外。符号约定见 [FluentWallTorque.py](../program/SurrogateModels/FluentWallTorque.py)。随包附有 20 个开发算例的进出口面几何，原始 CAS/DAT 及最终测试边界提取环境不在下载包内。复现原生边界提取需要相应 Fluent 文件。

本目录和发布附件适用 [MITNC-1.1](LICENSE)。
