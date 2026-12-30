# PumpHarness v1.0.0

English · [中文](README.md)

[Operating guide](program/README.en.md) · [CFD data](data/README.en.md) · [License](../LICENSE)

PumpHarness connects blade design, CFD, surrogate training and optimization for a lead-cooled fast reactor main pump. An engineer defines the inputs and reviews resource-intensive steps. The workflow engine checks dependencies and dispatches the numerical programs. The monitor reads task events and results from SQLite. An optional local Qwen server can select a predefined workflow. Surrogate prediction runs directly without a language model.

| Stage | Inputs and outputs |
|---|---|
| Geometry | Five span stations define a blade. Section checks precede CAD, mesh generation and Fluent. |
| Simulation | The solver records hydraulic performance, exports fields and verifies forces on rotating walls. |
| Training | Separate blade and operating-point datasets support two types of surrogate. |
| Deployment | Inspect the three-dimensional field or optimize blade parameters with NSGA-II. |
| Review | Examine the Pareto front, operating curves, execution history and PDF. A selected blade can return to CFD for verification. |

The [program](program/) directory contains the launchers, numerical modules, interface and reduced example fields. The Windows ZIP also includes one inference checkpoint. Source checkouts restore it on first use. The [data](data/) directory indexes the full-resolution fields distributed as release assets.

## Retained model

HFB-CFNO trial `f41cd5fd2e495537` was selected using the original selection key at epoch 900 with seed 42 and 13,510,913 equivalent real parameters. TR01–16 were used for fitting and TR17–20 for internal validation. Four validation designs give six pairs. TE01–05 remain reserved for frozen interpolation tests.

| Quantity | Reference | Correctly ordered pairs | MAPE |
|---|---|---:|---:|
| Head H | Native Fluent report | 6/6 | 2.78% |
| Whole-rotor efficiency η | Native Fluent report | 5/6 | 3.15% |
| Characteristic velocity U* | CFD on the shared grid | 6/6 | 5.25% |

[Validation metrics](program/sample/best/best_validation.json) · [Training settings](program/sample/best/trial_config.json) · [Selection](program/sample/best/selection.json)

The model compares shapes at 210 rpm and 6.16069 L/s, density 10,650 kg/m³ and dynamic viscosity 0.0016 Pa·s. NSGA-II maximizes efficiency and minimizes U* subject to a minimum head. Confirm proposed designs with CFD, especially for close rankings and geometries outside the training range.

## What was tested

On Windows with Python 3.11, both launchers responded, the CPU demonstration generated a PDF, and the monitor reported completion. A direct CPU prediction on training case TR01 gave H = 0.17290 m, η = 0.77111 and U* = 1.53690 m/s. This checks deployment consistency. The 20 development cases were imported offline and their native reports and inlet/outlet geometry verified. The release check did not repeat Fluent runs, full GPU training or Qwen inference. The portable monitor tracks jobs in this copy. Workstation-specific startup services, client settings and prior job history stay on the original machine.
