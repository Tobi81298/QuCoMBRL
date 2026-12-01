# data/

Local data root for QuCoMBRL.
(except this README). The contents come from the Zenodo archive ([10.5281/zenodo.24715757](https://doi.org/10.5281/zenodo.24715757)):

```bash
python scripts/download_data.py     # from the repository root
```

The notebooks read from `<repo root>/data` (and the trained networks from `<repo root>/models`).

## Layout

```
data/paper_tests/
├── random_diff_seed_number_grape/
│   ├── 100000_try_101x5_nested/   # the paper's 100k test tasks + GRAPE (best of 1/5/10/20 restarts)
│   └── 100000_offgrid/            # 100k off-grid tasks + GRAPE (best of 20)
├── triangle_plot_data/            # GRAPE duration sweeps (5 ... 450 us) for single tasks
└── nn_initialized_grape/          # GRAPE started from the network pulses, same sweeps
```
