# FreqD-LBM for QCM simulations with rigid deposits
This is an implementation of the Frequency-domain lattice Boltzmann method as used in (TODO: link to paper). The code is based on the [original code](https://github.com/DJohannsmann/FreqD-LBM) used in [Johannsmann et al. (2025), *The Frequency-Domain Lattice Boltzmann Method (FreqD-LBM): A Versatile Tool to Predict the QCM Response Induced by Structured Samples*](https://doi.org/10.1002/adts.202401373), however we use a different set of geometries and a CLI based entrypoint with config files; other geometries and a GUI have been stripped away in this version. This code also uses JAX GPU acceleration that is based on code written by [Paul Häusner](https://github.com/paulhausner). OpenAI Codex and Claude Code were used as aids when designing and writing this code.

## Requirements
Python ≥3.10. Running `python -m pip install .` reads `pyproject.toml` and installs NumPy, Numba, SciPy and lmfit if compatible versions are not already installed. GPU use requires CUDA-compatible JAX, installed separately.

## How to run
Create `config.json` with your simulation settings (see Config), then install and run:

```bash
python -m pip install .
freqdlbm config.json
```

Outputs are written to `folder` (default: `results`). Read the `.txt` as a tab-separated table: `Dfbyn` and `DGbyn` are the 3D frequency and half-bandwidth shifts divided by overtone order (Hz); 2D reports cylinder force per length in lattice units. The `.cfg` records settings and results. Read field/history `.npz` files with `numpy.load(path)`; use `.files` to list arrays.

## Config
The code supports three geometries: a circular or elliptical cylinder in 2D, an upright cylinder attached to the QCM in 3D, and a periodic array of hemispheres or spherical caps attached to the QCM in 3D.
Use a flat JSON object; omitted settings use defaults.

### Simulation config

| Parameter | Default | Meaning |
| --- | --- | --- |
| `ProblemType` | `CylinderQCM3D` | `Cylinder2D`, `CylinderQCM3D` or `HemiSphereArrayQCM3D` |
| `GeometryFile` | `null` | Required sphere/cap geometry JSON for `HemiSphereArrayQCM3D` |
| `folder` | `results` | Output directory |
| `fname0` | `test` | Result filename prefix |
| `ComputeBackend` | `numba` | `numba` or `jax` |
| `JAXDevice` | `auto` | `auto`, `cpu` or `gpu`; GPU requires CUDA-compatible JAX |
| `JAXPreallocate` | `false` | Allow JAX GPU-memory preallocation |
| `JAXBatchSteps` | `1` | Steps per JAX batch (2D only) |
| `FieldOutput` | `slices` | `none`, `slices` or `volume`; 2D slices save the full plane |
| `SaveRingInHistory` | `true` | Save response and 3D solid-force histories, including failed runs |
| `ExtrapolateCylinder3DFields` | `false` | Extrapolate cylinder $x$-velocity slices |
| `ExtrapolateCylinder3DVolume` | `false` | Extrapolate all volume velocity components; requires the preceding option and `FieldOutput="volume"` |
| `ExtrapolateCylinder3DForce` | `false` | Independently extrapolate cylinder force and require its convergence |
| `Cylinder3DFieldFitSnapshots` | `20` | Retained snapshots for field extrapolation; minimum 3 |
| `SaveCylinder2DFields` | `false` | Legacy field flag; explicit `true`/`false` selects volume/none unless `FieldOutput` is specified |
| `SaveCylinder3DFields` | `false` (`true` for sphere/cap arrays) | Same legacy behaviour for 3D |

Fields contain complex velocity, density perturbation, coordinates and solid masks. Field values use lattice units; coordinates use nm. Density is not extrapolated. Final fields require convergence.

### Numerical parameters

Ring-in time is $t_{RI}=n_y^2$ lattice steps.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `Dx_nm` | `5` (`1` for sphere/cap arrays) | Lattice spacing (nm); domain dimensions must give integer grid counts |
| `Lambda_TRT` | `0.25` | Fixed TRT parameter |
| `CylBoundaryCondition` | Problem-dependent | Fixed: `PeriodicXY` for 2D (physical $x,z$), `PeriodicXZ` for 3D |
| `TopClearanceDeltaFactor` | `5` | Required particle-top clearance divided by `delta0_nm`; sphere/cap arrays only |
| `ReferenceMethod` | `ring_in` | Bare-liquid reference: `ring_in` or `direct` sparse solve; 3D only |
| `TargetSlopeFitResults` | `20` | Maximum absolute real/imaginary fit drift (Hz per overtone per $t/t_{RI}$); reference limit is ten times stricter; 2D uses force units |
| `MaxtbytRI` | `100` | Maximum $t/t_{RI}$, checked at convergence checks |
| `SigSmoothDfcbynsFac` | `0.01` | Gaussian history smoothing width divided by elapsed steps; 0 disables |
| `PrintIntervalFac` | `1` | Convergence-check interval divided by $t_{RI}$; at least one fit interval |
| `RingInFitIntervalSteps` | `0` | Fit cadence; 0 selects 5% of $t_{RI}$, minimum 10 steps |
| `RingInResponseLimitFactor` | `10000` | Raw-response instability limit relative to the reference/initial response scale |
| `MaxRingInSteps` | `0` | Maximum steps; 0 disables |
| `RingInDeadlineEpoch` | `0` | Unix-time deadline (seconds); 0 disables |
| `RingInCheckpointIntervalSteps` | `0` | Rewrite enabled histories every N steps; 0 disables checkpoints |

### Physical parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `n` | `7` | Positive integer overtone order |
| `f0_SI` | `5000000` | Fundamental frequency (Hz) |
| `Zq_SI` | `8800000` | Quartz acoustic impedance ($\mathrm{kg\,m^{-2}\,s^{-1}}$) |
| `etaabsBulk` | `1` | Relative liquid-viscosity magnitude; used to derive the default penetration depth |
| `tandelBulk` | `1e33` | Liquid loss tangent; large values approximate a Newtonian liquid |
| `delta0_nm` | `null` | Fundamental penetration depth (nm); `null` selects $252\sqrt{\mathtt{etaabsBulk}}$; at overtone $n$, $\delta=\delta_0/\sqrt n$ |
| `RCyl_nm` | `100` | Cylinder radius (nm) |
| `CylRadiusX_nm` | `null` | Ellipse semi-axis along $x$ (nm), 2D only; set both semi-axes |
| `CylRadiusZ_nm` | `null` | Ellipse semi-axis along physical $z$ (nm); otherwise use `RCyl_nm` |
| `HCyl_nm` | `200` | Upright cylinder height (nm), 3D only |
| `CylBoxWidth_nm` | `4000` | Periodic width (nm); both lateral directions in 3D |
| `CylBoxHeight_nm` | `4000` | Domain height (nm); second periodic extent in 2D |
| `CylUx_LBM` | `1` | Imposed 2D cylinder velocity along $x$, lattice units |
| `CylUz_LBM` | `0` | Imposed 2D cylinder velocity along physical $z$, lattice units |

In 3D, the QCM and attached solids have unit $x$-velocity amplitude. Liquid lattice density is 1 and Newtonian lattice viscosity is $1/6$. 

Older fixed or ignored compatibility keys are listed in [config.py](freqdlbm/config.py); they are not independent simulation controls.
