# Benchmarks and provenance

The IDs below address entries in [examples/index.json](../examples/index.json). Each entry records a relative archive origin, a launch command and the mapping from the deduplicated sources to an isolated case. There are 42 configurations, including four FVM runs. The N = 256 convergence point reuses the Le = 100 configuration of the first benchmark.

| ID prefix | Problem and settings | Figures |
| --- | --- | --- |
| 01 | 1D solutal melting, Le = 1, 10, 100, 1000. LBM N = 256, FVM N = 2048, FVM time step 0.00025 | 1 |
| 02 | Self-convergence, Le = 100, six grids from 64 to 2048 | 2 |
| 03 | Planar multicomponent melting and freezing, 512 × 8. The archived integration spans 360 time units with output every 94,371 steps. The figure compares at t = 300 | 3 |
| 04 | Fully liquid double diffusion, 384 × 256, four Lewis numbers | 4–5 |
| 05 | Rayleigh–Bénard convection with a melting boundary, 512², Ra = 500,000 | 6 |
| 06 | Double-diffusive melting, 1024², t = 20 | 7–8 |
| 07 | Double-diffusive solidification, 1024², t = 20 | 9–10 |
| 08 | Cooled cylinder, pure water, 800², 0.175 mm spacing, through 74 min | 11–12 |
| 09 | Axisymmetric sphere melting at 0, 3.4, 7 and 10 wt%, 150 × 500 | 13–14 |
| 10 | Scalar entropic and all-MRT comparison, 1024², four Lewis numbers per operator | 15–16 |

### Run conventions

* Cases 01–02 populate `gpu_fp64_config/`. The independent reference writes `reference/`. Cases 03–07 and 10 use `preflight/` or `full/`. Kernel and harness variants are selected by the file map. Read the active driver before interpreting flags inherited from the baseline.
* Case 08 reproduces two stages. The original water calculation stopped at step 3,756,439. A thermal guard was used on continuation from step 3,750,000. The packaged driver goes directly to that checkpoint, then invokes the guarded recovery through step 4,440,000. The supported preset is pure water with gray flow coupling. Other historical flags may depend on unbundled modules.
* Case 09 first produces `wt<value>_1200/`, then checks the checkpoint against the 1200 s fields. It continues under `with_pure_water/to_meltout/` until the geometric melt-out criterion or the 4000 s cap.
* Case 10 compares entropic and MRT scalar collisions with a common pressure-based flow model. Check each run's completion status before comparing fields at a specified time.
* CPU packaging tests check reconstruction and hashes. Full numerical trajectories and GPU compatibility have not been retested for this distribution.
