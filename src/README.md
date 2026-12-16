# Source organization

The working directory of a simulation is assembled by [run.py](../run.py) using [the case map](../examples/index.json). Execute the assembled driver in its own folder. Importing arbitrary modules directly from this directory can select the wrong kernel variant.

* `warp/` contains the first distinct copy of each shared driver or kernel.
* `variants/` holds same-named files with different contents. A folder name identifies the first case that provided that version. Multiple cases can share it.
* `cylinder_icing/` and `sphere_melting/` contain experiment-specific drivers and boundary code. The sphere source tree is reconstructed with its original relative CUDA include paths.

Source differences are retained by content. The packaging pass removed machine paths from metadata, updated the corresponding file checksums, and adapted archive lookup and job launch code. Legacy plotting routines and embedded reference curves were removed. [Metadata hashes](../docs/metadata_hashes.json) map original SHA-256 values to the distributed files. Solver variants and physical parameters were kept separate. Use a fresh working directory for each run.
