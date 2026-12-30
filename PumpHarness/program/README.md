# 主泵设计工作台与监视器

[English](README.en.md) · 中文

[下载含模型的 Windows 完整包](https://github.com/LokimuKH19/Pump_Blade_Optimization_PINN_Framework/releases/download/pump-harness-v1.0.0/PumpHarness-v1.0.0-Windows.zip)。Git 源码版在首次自检或启动时自动下载该包，校验后只提取推理权重。离线使用可将同名 ZIP 放在 program 目录再运行自检。

## 首次使用

Windows 10/11 x64，Python 3.11 x64，安装时启用 py 启动器。将整个 program 目录解压到可写的短路径。保留 sample 和 SurrogateModels 的相对位置。

1. 双击 **setup.cmd**。首次安装联网创建 .venv 并检查网格策略、几何、数据与权重。已有相应环境也可直接运行 `python check.py`。
2. 双击 **主泵设计工作台.cmd** 打开 [工作台](http://127.0.0.1:8867/)。双击 **主泵监视器.cmd** 打开 [监视器](http://127.0.0.1:8865/training)。重复启动会打开已有页面。任务结束后在相应控制台按 Ctrl+C 关闭服务。
3. 在工作流页选择「完整演示」，叶型分支选 KRR，种群 4、代数 1，工况选相似换算。按页面按钮执行。工作台依次导入 20 个缩减场、拟合、部署、优化型线、生成相似工况、拟合工况曲线、分析水力性能并输出 PDF。结果保存在 `work/runs/<任务编号>/report.pdf`。对照用的 12 个稳态点来自另一固定叶型，不能用作新设计的实算结果。
4. 单独体验神经算子时，在流场页选 HFB-CFNO、CPU 和 TR01，执行预测。可调整五个展向截面的型线参数，检查几何约束后重新计算。页面显示压力、速度分量、绝对与相对速度及粒子轨迹。初始场来自随包模型的一次 CPU 推理。粒子用于显示稳态速度场。
5. 监视器每 3 秒读取任务、近期日志、CFD 监测量及已完成验证轮次的排序与误差。流程确认、停止与失败重试在工作台处理。关闭浏览器后保留服务窗口即可继续运行。

## 数据与训练

`py -3.11 fetch_data.py` 默认下载 TR01–20 并校验。完整下载另加 `--all`。可用 `--from-dir 路径` 读取离线 ZIP。下载目标为 work/fields。手动演示只使用 sample 内的缩减场。原始 CFD 场用于 64³ 网格的神经算子训练。

在 .venv 中安装与显卡驱动匹配的 [PyTorch CUDA 版本](https://pytorch.org/get-started/locally/)，用 `.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"` 核对。选择叶型训练流程，分支可选 HFB-CFNO、RCM-A 空洞卷积、RCM-B 盒均值差、RCM-AB 混合。训练轮数取 25 的倍数。确认任务后读取 16/4 划分，按 25 轮间隔验证和保存。重型任务启动前预留 30 GiB 工作盘空间。随包 best_checkpoint.pt 仅供推理，训练从配置创建新任务。导入训练样本与优化都无需调用语言模型。

## CAD 与 Fluent

默认演示使用内置几何和流场。新算例实体建模需独立的 pythonocc-core 环境，网格由 Gmsh 生成。Fluent 执行器按 2020 R2 的 TUI 和设置文件编写，使用本机已授权的求解器。在 PowerShell 中按实际路径设置以下变量，从同一窗口启动工作台。

```powershell
conda create -n blade_cad -c conda-forge python=3.9 pythonocc-core=7.7 numpy scipy pyvista matplotlib
$env:CAD_PYTHON = 'C:\Miniforge3\envs\blade_cad\python.exe'
$env:FLUENT_EXE = 'C:\Program Files\ANSYS Inc\v202\fluent\ntbin\win64\fluent.exe'
.\主泵设计工作台.cmd
```

选择「独立仿真」，按顺序审核实体、划网格和 Fluent 计算。TR17 参考网格为 475,163 单元，其他叶型沿用同一网格尺寸策略。工作台按每 100 步采样，最早 9000 步判断，最多 16000 步。最近六点覆盖至少 500 步，H、η、驱动转矩相对极差各不超过 5%，质量与流量偏差各不超过 0.2%，另查物理范围和原生壁面转矩。残差供诊断。选「新叶片实算」时使用已保存的型线并指定 6–31 个不同流量。保留 TEMP 中的原生检查点直至核验结束。

## 可选的 Qwen

从 [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) 选择与硬件匹配的 llama-server。小模型可从 [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) 获取 Q4_K_M 文件。工作站大模型使用 [Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 的 UD-IQ2_XXS 分片，需将同一量化版本的全部分片放在一起。权重和推理服务按各自许可另行获取。

在模型目录下按实际文件名执行其中一条命令，页面监督对话选择相同别名。第二条使用支持该模型的 GPU 构建，显存紧张时调低 -ngl。每次只占用一个 8868 端口。

```powershell
llama-server.exe -m qwen2.5-0.5b-instruct-q4_k_m.gguf --alias qwen2.5-0.5b-instruct --host 127.0.0.1 --port 8868 -c 4096 -ngl 0
llama-server.exe -m Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf --alias qwen4-35b-a3b --host 127.0.0.1 --port 8868 -c 4096 -ngl 8
```

首次可用「仅对话」检查响应，再用「按编排执行」提交选定流程。「由 Qwen 选流程并执行」匹配预设模板。故障单次调用默认关闭。个人记录保存在 work/studio.sqlite3，可将 Markdown 笔记放入 work/knowledge/notes 后重启工作台。公开分享时排除 work、.venv、私有配置和模型服务密钥。

程序适用随附 LICENSE。数值结果用于研究，报告应区分代理预测、相似换算和实算结果。
