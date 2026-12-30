# LFR Main Pump Ternary Impeller Structure Optimization 🚀💧

## Run the integrated workflow from this checkout

Use Windows x64 with Python 3.11 and a writable checkout. Run these commands at the repository root. The two CPU examples run with the installed dependencies and the tracked sample data, including on an offline machine.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe pump.py geometry
.\.venv\Scripts\python.exe pump.py demo
```

The geometry command checks the TR01 sections and samples the blade surfaces. The demonstration fits a CPU surrogate on reduced Fluent fields, runs one NSGA-II generation, builds a similarity curve and writes a PDF below `PumpHarness/program/work/runs`. It uses a separate job database. The PDF reports the design and the provenance of the comparison curves.

Use the same interpreter with `pump.py check`, `pump.py studio` and `pump.py monitor` for neural inference and the two web services. The first check or launch restores the HFB checkpoint from the verified Windows release. For an offline installation, place the downloaded release ZIP next to [bootstrap.py](PumpHarness/program/bootstrap.py). The [complete Windows ZIP](https://github.com/LokimuKH19/Pump_Blade_Optimization_PINN_Framework/releases/download/pump-harness-v1.0.0/PumpHarness-v1.0.0-Windows.zip) already includes the checkpoint. Qwen is optional and downloaded separately.

## Research progression · October–December 2026

| Engineering question | Experiment and implementation |
|---|---|
| Can one geometry definition serve modelling and prediction? | [Five span stations](BladeOptimizerLFR/Readme.md) feed the CAD surface, legality checks and field inputs. TR17 supplied the mesh study. |
| Does an operator preserve differences between designs? | [25 independent geometries](PumpHarness/data/) at 210 rpm. Select on 16/4, keep five convex-hull interpolation cases separate. Compare head, whole-rotor efficiency and characteristic speed rankings before MAPE. |
| Where should high-frequency parameters go? | [Single-case tests](SurrogateModels/500EpochConvergenceTests/README.md) motivated a [multiscale local-branch experiment](SurrogateModels/Readme.md). The ongoing experiment retains the low-frequency backbone and compares dilated filters with differences of local averages. |
| How does a prediction lead to a design? | [NSGA-II](PumpHarness/program/SurrogateModels/PumpStudio/models.py) maximizes efficiency and minimizes characteristic speed under a head constraint. The [workbench](PumpHarness/program/README.md) records selections, approval and numerical output. |

The original module folders document earlier experiments. The root CLI resolves all integrated imports from the versioned source under `PumpHarness/program`, so older modules of the same name cannot silently replace the current operators.

> For Academic/Educational purpose only. Commercial use is NOT ALLOWED.

## PumpHarness v1.0.0

[English operating guide](PumpHarness/program/README.en.md) · [中文操作说明](PumpHarness/program/README.md) · [Workflow and results](PumpHarness/) · [CFD dataset](PumpHarness/data/README.en.md) · [Release downloads](https://github.com/LokimuKH19/Pump_Blade_Optimization_PINN_Framework/releases/tag/pump-harness-v1.0.0)

Start in **[PumpHarness/program](PumpHarness/program/)** for the integrated Windows workflow. Run `setup.cmd` with Python 3.11 installed, then open `主泵设计工作台.cmd` and `主泵监视器.cmd`. The CPU example includes blade geometry, reduced fields, a trained HFB-CFNO model, NSGA-II optimization and PDF reporting. Full Fluent fields are separate downloads. Qwen is optional.

The earlier [BladeOptimizerLFR](BladeOptimizerLFR/) and [SurrogateModels](SurrogateModels/) directories remain available for the original research code. The integrated package has its own copies of the required modules. See [LICENSE](LICENSE) for MITNC-1.1 terms.

## 1. Background

### 1.1 Digital Twin Goals and Ternary Impeller Structure
Our ultimate goal is to build a digital twin system for the Lead-cooled Fast Reactor (LFR) main pump that integrates **simulation, design, and operational control** in one seamless workflow. This allows us to model the full life cycle of the pump and apply it to the analysis of the LFR primary loop system.  

So far, we've successfully used a **Multi-Input PINN (Physics-Informed Neural Network)** surrogate model to simulate and control the flow inside a given pump structure. By feeding in operating conditions like **flow rate and rotation speed** through extra input channels, the model can calculate velocity and pressure distributions in real-time, enabling multi-objective optimization of pump operation. ⚡

Now, we're taking it a step further. We want the surrogate model to **automatically predict flow fields for different structural parameters**. This enables faster calculations for fluid-structure interaction, corrosion analysis, and low-cost multi-objective structural optimization.

The challenge? Changing structural parameters messes with both the **solution domain and boundary conditions**, which is trickier than just tweaking operating conditions. To handle this, we need to:

- Identify key structural parameters 🔍  
- Handle **topology changes and domain variations**  
- Build datasets for complex boundary conditions  
- Adapt surrogate models for structure-driven optimization  

We classify structural parameters into two groups:

1. **Non-blade-related parameters**: affect installation rather than shape (e.g., number of blades, shaft radius, pump casing radius, blade tip clearance). These are sparse and mostly derived from industrial requirements.  
2. **Blade geometry parameters**: uniquely define blade shape (e.g., profile and thickness). These are dense and are the main source of complex boundary conditions.  

In short: non-blade parameters are easy, blade parameters are tricky. Our key strategy: **sparsify the blade description** to reduce optimization variables while maintaining accuracy, and decouple the two parameter groups wherever possible. 🎯

---

### 1.2 LFR Main Pump Structural Optimization
Unlike conventional centrifugal pumps, LFR pumps **care deeply about cavitation** and also face challenges from **high-temperature, high-density coolant flows** that cause fatigue and corrosion in complex geometries. Traditional pump design experience doesn’t transfer directly.  

Fatigue and corrosion are directly linked to flow patterns, meaning **flow optimization is unavoidable**. However, experimental data for lead and lead-bismuth alloys are limited, so simulating flow under various pump geometries is essential.  

To optimize, we need **precise, quantitative geometric parameterization**, enabling advanced optimization methods to work their magic. 🪄  

Our contribution?  

- **Reduce computation per simulation** 🏎️  
- **Shorten the overall design cycle** ⏱️  
- **Support complex, changing boundary conditions** 🌊  


In short: we make pump optimization faster, smarter, and slightly more magical. ✨

# Configuration
```cmd
conda env create -f environment.yml
conda activate blade-geometry
```

## Note

> OCC's `Sewing` function has difficulty stitching fine geometric details, so the geometry must be modeled in millimeters (mm). After modeling, uniformly scale the resulting geometry up by a factor of 1,000 before generating the mesh.
