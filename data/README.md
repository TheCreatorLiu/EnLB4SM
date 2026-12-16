# Simulation data

| Package | Results | Figures | Files | Size (MB) |
| --- | --- | --- | ---: | ---: |
| 01_FVM.zip | Solutal melting, independent FVM reference and grid convergence | 1–2 | 17 | 0.30 |
| 02_Convection.zip | Planar phase change, convection and double diffusion | 3–10 | 29 | 275.36 |
| 03_Cylinder_Sphere.zip | Simulated cylinder icing and sphere melting | 11–14 | 25 | 109.77 |
| 04_Stability.zip | Entropic and MRT fields and relaxation histories | 15–16 | 8 | 66.07 |

Run from the repository root. The first command installs the local packages. The second verifies all installed files. The third installs just the first package.

~~~sh
python data/download_data.py --source release_assets
python data/download_data.py
python data/download_data.py --source release_assets --pack 01
~~~

The source can also be an HTTPS directory containing the ZIPs. [manifest.json](manifest.json) supplies archive and file SHA-256 digests. Existing files are checked before use. Select a new directory with `--dest` to keep separate copies.

CSV files carry column headers. Read NumPy archives with pickle disabled. Fields for Figures 4–10 use horizontal and vertical coordinate order. Figure 11 uses image order (y, x). Figure 13 contains the meridional half-plane. Figure 15 contains temperature, mixture concentration, liquid fraction, time and interface width. Figure 16 contains sampled relaxation diagnostics. Full simulation checkpoints are excluded.
