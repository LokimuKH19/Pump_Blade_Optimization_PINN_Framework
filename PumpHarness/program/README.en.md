# PumpHarness operating guide

English · [中文](README.md)

[Download the Windows ZIP](https://github.com/LokimuKH19/Pump_Blade_Optimization_PINN_Framework/releases/download/pump-harness-v1.0.0/PumpHarness-v1.0.0-Windows.zip) for a copy with the inference weights. In a source checkout, setup or first launch restores the model from this official ZIP after checksum verification. For offline restoration, put the ZIP next to bootstrap.py with its original filename. No Qwen weights are distributed.

## Setup and first run

Use Windows 10 or 11 x64 and Python 3.11 x64 with the Windows py launcher. Extract the program directory to a short, writable path. Keep sample and SurrogateModels in their original positions. The interface uses Chinese labels. The instructions below identify the controls by their visible names.

1. Run **setup.cmd**. It creates a local .venv, installs packages from requirements.txt and checks mesh settings, geometry, samples and weights. With an existing environment, run `python check.py`.
2. Run **主泵设计工作台.cmd** for the [design workbench](http://127.0.0.1:8867/) and **主泵监视器.cmd** for the [monitor](http://127.0.0.1:8865/training). Reopening a launcher brings up the running service. Keep the console windows open while jobs run. After jobs finish, press Ctrl+C in each console to stop its service.
3. On the workflow page choose **完整演示** (full demonstration), select KRR, set population to 4 and generations to 1, then select **相似换算** (similarity scaling). Run the workflow. It imports 20 reduced fields, fits and deploys a blade surrogate, optimizes the shape, scales operating points, fits a curve, evaluates hydraulics and creates `work/runs/<job-id>/report.pdf`. The optional 12 Fluent reference points belong to a different fixed blade. Evaluate a new design using its own CFD cases.
4. For direct neural inference, select HFB-CFNO, CPU and TR01 on the field page. Predict, edit the five span stations and check geometry before predicting again. Inspect pressure, velocity components, absolute and relative speeds, and particle paths in the steady field. The initial scene is a saved CPU prediction.
5. The monitor refreshes every three seconds. It displays recent output, CFD monitors, validation rankings and errors. Use the workbench to approve, stop or retry jobs. Closing a browser tab leaves the console services running.

## Training data and devices

Run `py -3.11 fetch_data.py` for the 20 development cases. Use `--all` to include the five held-out cases or `--from-dir PATH` for local ZIP files. The destination is work/fields. The CPU demonstration uses the included reduced fields. Neural training preprocesses the full CFD fields on a 64³ grid.

Install a compatible [CUDA build of PyTorch](https://pytorch.org/get-started/locally/) into .venv. Check it with `.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"`. Select **叶型训练** (blade training), choose HFB-CFNO, RCM-A (dilated convolution), RCM-B (box differences) or RCM-AB (combined), and specify 25–5000 epochs in multiples of 25. Approve the job. The workflow uses a fixed 16/4 split with validation and checkpoints every 25 epochs. Keep 30 GiB free on the working drive before heavy jobs. The bundled checkpoint is for inference. A new training job starts from its configuration.

## CAD, meshing and Fluent

New solids require a separate pythonocc-core environment. Gmsh generates the mesh. The solver adapter uses the Fluent 2020 R2 text interface and settings, and requires a licensed installation. Set the actual paths in PowerShell before launching the workbench from that window.

```powershell
conda create -n blade_cad -c conda-forge python=3.9 pythonocc-core=7.7 numpy scipy pyvista matplotlib
$env:CAD_PYTHON = 'C:\Miniforge3\envs\blade_cad\python.exe'
$env:FLUENT_EXE = 'C:\Program Files\ANSYS Inc\v202\fluent\ntbin\win64\fluent.exe'
.\主泵设计工作台.cmd
```

Select **独立仿真** (standalone simulation), then review the CAD, mesh and Fluent steps. TR17 used a 475,163-cell reference mesh. The same sizing policy gives different counts for different blades. The workbench samples every 100 iterations, checks acceptance from iteration 9000 and stops at 16000. Across six samples spanning at least 500 iterations, the range divided by the absolute mean must be at most 5% for H, η and drive torque. Mass imbalance and flow deviations are each limited to 0.2%. Physical ranges and native wall torque are checked separately. Residuals serve as diagnostics. For **新叶片实算** (new-blade CFD), use a saved design and 6–31 distinct flow rates. Keep native checkpoints in TEMP until verification finishes.

## Optional local language model

Choose a compatible llama-server build from [llama.cpp](https://github.com/ggml-org/llama.cpp/releases). Obtain Q4_K_M from [Qwen2.5 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) or both UD-IQ2_XXS shards from [Qwen4 35B A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). Keep all shards together. Each model and runtime has its own license.

Run one command in the model directory with the actual file names. Match the service alias in the supervision panel. The second example requires a supported GPU build. Reduce -ngl if memory is limited.

```powershell
llama-server.exe -m qwen2.5-0.5b-instruct-q4_k_m.gguf --alias qwen2.5-0.5b-instruct --host 127.0.0.1 --port 8868 -c 4096 -ngl 0
llama-server.exe -m Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf --alias qwen4-35b-a3b --host 127.0.0.1 --port 8868 -c 4096 -ngl 8
```

Use **仅对话** (chat only) to test responses. **按编排执行** runs the selected workflow. **由 Qwen 选流程并执行** lets Qwen choose a template. The optional single call on failure is off by default. Personal notes are stored in work/studio.sqlite3. Add Markdown files in work/knowledge/notes and restart the workbench to index them. Exclude work, .venv, private settings and credentials when redistributing code.

See LICENSE. Distinguish predicted responses, similarity estimates and Fluent results in research reports.
