# QuCoMBRL

[![arXiv](https://img.shields.io/badge/arXiv-2606.24507-b31b1b.svg)](https://arxiv.org/abs/2606.24507)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Quantum Control via Model Based Reinforcement Learning.** Code for the
single-spin universal-rotation pulses in the paper **"Uncovering Latent
Structures in Robust Pulse Sequences: A Model-Based Reinforcement Learning
Approach for Adaptable Quantum Control"**
([arXiv:2606.24507](https://arxiv.org/abs/2606.24507)).

A neural network maps a target rotation, pulse duration and robustness settings
directly to a control pulse. It is trained by backpropagation through a
differentiable model of the spin dynamics.

## Repository layout

```
qucombrl/
  models/       network (FCEMAModel_2) and optional pulse symmetry
  simulation/   differentiable single-spin dynamics
  losses/       infidelity objective
  tasks/        sampling of target rotations and robustness conditions
  training/     optimizers, schedules, train and test steps
  utils/        configuration, GRAPE baselines, plotting, phase cleanup
  main.py       training entry point
scripts/        training configuration, data download
notebooks/      paper figures
docs/Manual.md  configuration reference
```

## Installation

Tested with Python 3.10.17 on an NVIDIA H100 (driver 610.43.02).

```bash
pip install -e .        # CPU
pip install -e ".[gpu]" # NVIDIA GPU, CUDA 12
pip install -e ".[notebooks]"  # additionally, to run the paper notebooks
```

## Training

```bash
python scripts/train_ur.py --family pos --layers 5 --width 512 --wandb-mode offline
```

`--family pos` trains rotation angles in [0, pi] and `neg` trains (pi, 2 pi].

Gradients use an analytic reversible backward pass through the spin propagation
(`ReversibleBackprop`, default on), about 1.8x faster per step at batch 128. The
published networks were trained with plain autodiff (`--autodiff`); both give the
same gradients up to floating-point rounding, so retraining yields equivalent but
not bit-identical networks.

## Reproducibility

With this environment, the same seed gave bit-identical parameters across
repeated short runs (6,240 steps) on the same GPU. The published models were
trained with an earlier data pipeline, so retraining gives statistically
equivalent rather than identical results. Use the checkpoints for the exact
numbers in the paper.

## Data and trained models

The trained networks, the test tasks and the GRAPE reference pulses are archived
on Zenodo ([10.5281/zenodo.24715757](https://doi.org/10.5281/zenodo.24715757)). Download and unpack them into this repository with

```bash
python scripts/download_data.py
```

This creates `models/` (the two trained networks of the paper, ~0.15 GB) and `data/` (~3.6 GB).
The notebooks in `notebooks/` then reproduce the paper figures without further
setup.

## Citation

If you use this code, please cite:

```bibtex
@article{kiermeyer2026qucombrl,
  title   = {Uncovering Latent Structures in Robust Pulse Sequences: A
             Model-Based Reinforcement Learning Approach for Adaptable
             Quantum Control},
  author  = {Kiermeyer, Tobias and Heydenreich, Thomas and Van Damme, L{\'e}o
             and Hohenemser, Sebastian and Marquardt, Florian and
             Glaser, Steffen J.},
  journal = {arXiv preprint arXiv:2606.24507},
  year    = {2026},
  eprint  = {2606.24507},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url     = {https://arxiv.org/abs/2606.24507}
}
```


## License

MIT — see [LICENSE](LICENSE).
