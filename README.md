# EnLB4SM

**EnLB4SM** is a GPU-accelerated entropic lattice Boltzmann solver for thermosolutal solidification and melting. Built with **NVIDIA Warp**, the main solver couples phase evolution, heat transfer and solute transport with incompressible flow.

![Flow speed and streamlines around an ice sphere melting in 3.4 wt% saline water at 5, 10, 15 and 20 minutes. Darker blue indicates faster flow.](docs/assets/sphere-melting.png)

*Flow speed and streamlines around a melting ice sphere in 3.4 wt% saline water* · [Case 09](examples/09_sphere_melting/README.md)

The solver uses entropic collisions for the scalar fields and a pressure-based multiple-relaxation-time (MRT) scheme for flow. The axisymmetric sphere benchmark shown above uses a separate CuPy/CUDA implementation. The collection also includes an independent finite-volume reference and an MRT scalar comparison.

## Start without a GPU

From the repository root, use Python 3.10 or newer. The first three commands need only the Python standard library.

~~~sh
python run.py --list
python -m unittest discover -s tests
python run.py 01-Le100 --prepare
~~~

The last command materializes a complete case in `runs/01-Le100/prepare/` and prints its launch command. Existing folders are protected. Use `--out NEW_DIRECTORY` for another copy.

## Simulation data

The [four data bundles](data/README.md) contain our numerical results for Figures 1–16. To unpack the local bundles and verify their SHA-256 digests, run

~~~sh
python data/download_data.py --source release_assets
python data/download_data.py
~~~

## Run a solver

The Warp cases require a CUDA-capable NVIDIA GPU. Install `requirements-warp.txt` in a compatible environment. The sphere case uses CuPy with a matching CUDA runtime. For the CPU finite-volume reference, install `requirements.txt`. Use a suitable compute node for full trajectories.

~~~sh
python run.py 01-Le100 --preflight
python run.py 01-Le100 --run
~~~

Each mode gets its own folder in `runs/`. The short run advances 2048 steps for Warp cases 01–07 and 10. Case 09 checks initialization and wall conditions. The FVM and cylinder runs have no short mode. Case 10 includes intentionally retained unstable trajectories. See [benchmarks](docs/benchmarks.md) before comparing endpoints.

## Repository layout

| Path | Contents |
| --- | --- |
| [examples](examples/index.json) | 42 case specifications, file maps, configurations and entry points |
| [src](src/README.md) | Shared kernels, case-specific variants and device sources |
| [reference](reference) | Independent FVM implementation and AFiD provenance |
| [data](data/README.md) | Verified download and extraction utility, package checksums |
| [tests](tests) | CPU-only package checks |

## Citation and rights

Citation metadata is provided in [CITATION.cff](CITATION.cff). The [MIT license](LICENSE) covers the contributors’ software and documentation. See [NOTICE.md](NOTICE.md).
