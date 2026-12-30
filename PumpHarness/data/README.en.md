# Full CFD fields for 25 impellers

English · [中文](README.md)

The [release](https://github.com/LokimuKH19/Pump_Blade_Optimization_PINN_Framework/releases/tag/pump-harness-v1.0.0) contains 25 separate case ZIPs totalling 977,104,073 bytes. Each includes blade parameters, absolute velocity and pressure fields, operating conditions, native hydraulic results, wall geometry and forces, and the torque verification record. Original CSV and NPZ bytes are preserved. Local absolute paths were removed from JSON metadata. Solver restart files remain on the original workstation.

Run one of these commands in the program directory. They import the development set, one selected case, the full set including held-out cases, or locally downloaded ZIPs, respectively.

```powershell
py -3.11 fetch_data.py
py -3.11 fetch_data.py --case TR01
py -3.11 fetch_data.py --all
py -3.11 fetch_data.py --from-dir .\archives
```

The importer checks the ZIP, CSV, NPZ and JSON hashes against the [manifest](manifest.json) before installing a case in program/work/fields. Existing directories are verified on a repeat run. Reserve about 3 GiB for extraction and additional space for training caches and checkpoints. Importing data does not start a solver or a training job.

TR01–16 are training cases, TR17–20 are internal validation cases and TE01–05 are reserved for a frozen final evaluation. The wall archive includes both rotating and stationary surfaces. [FluentWallTorque.py](../program/SurrogateModels/FluentWallTorque.py) integrates pressure and viscous moments over the rotating hub and blades, excluding the stationary shroud. Inlet and outlet geometry is included for the 20 development cases. Re-extracting native boundaries or preparing the final test boundary geometry requires the corresponding Fluent CAS/DAT files, which are outside this release.

The [MITNC-1.1 license](LICENSE) applies to the data and release assets.
