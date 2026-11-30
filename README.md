# DepBloom

Official code for the paper **"DepBloom: A Dependency-Aware Framework for Multi-GPU Temporal Graph Neural Networks Training"**.

This repository is built on top of GNNFlow and evolves from earlier PipeTGL-style pipeline training code. The current implementation focuses on accelerating memory-based TGNN training on multiple GPUs by relaxing non-critical dependencies while preserving the ones that matter for model quality.

## Overview

DepBloom improves multi-GPU TGNN training with three ideas:

1. **Temporally bounded spatial partitioning**
   - Split the event stream into temporal windows.
   - Reorder events inside each window into topology-aware sub-chains.
   - Run sub-chains in parallel while synchronizing only at window boundaries.

2. **Intra-batch memory refinement**
   - Enlarge effective batches for better pipeline utilization.
   - Recover missed short-range dependencies inside a large batch through memory refinement over ordered micro-batches.

3. **Critical-path optimization**
   - Prioritize urgent memory updates.
   - Move non-critical synchronization and preprocessing work off the latency-sensitive path.

The paper PDF used for this repository is included as [DepBloom.pdf](./DepBloom.pdf).

## Repository Layout

- [scripts/pipeTrain3.py](./scripts/pipeTrain3.py): main single-node multi-GPU training entry for DepBloom.
- [scripts/pipeTrain_multi_node.py](./scripts/pipeTrain_multi_node.py): multi-node launcher path, kept for distributed experiments.
- [modules/](./modules): TGNN model, memory system, samplers, communication, and refinement components.
- [baseline/](./baseline): older baseline implementations kept for comparison.
- [config.py](./config.py): default model and dataset configurations.

## Environment

Tested development environment from the project history:

- Ubuntu 22.04
- CUDA 12.4
- g++ 9.4
- cmake 3.23
- Python 3.10+
- PyTorch 1.10+
- DGL 1.1.1+ with CUDA support
- numpy
- pandas
- scikit-learn
- tqdm

Additional runtime dependencies used by the current code:

- [GNNFlow](https://github.com/jasperzhong/GNNFlow)
- `pymetis` for topology-aware sub-chain partitioning when `--sub-chain-partition metis` is used

## Installation

Clone this repository:

```bash
git clone <your-repo-url>
cd PipeTGL-chain
```

Install GNNFlow first:

```bash
git clone https://github.com/jasperzhong/GNNFlow.git
cd GNNFlow
python setup.py install
cd ..
```

Then install the remaining Python packages in your environment.

## Supported Datasets

The current training script accepts:

- `REDDIT`
- `GDELT`
- `LASTFM`
- `MAG`
- `MOOC`
- `WIKI`
- `WIKI_TALK`
- `TEST`

The repository includes a download helper:

```bash
cd scripts
bash download_datasets.sh
```

Note: the downloader and training scripts do not use a perfectly unified data path. In the current code, `scripts/pipeTrain3.py` reads from `../data` relative to its execution directory. If you change how you launch training, make sure the dataset directory matches that path.

## Main Training Entry

The main implementation in this repository is:

```bash
python scripts/pipeTrain3.py --help
```

For multi-GPU training on one machine, the provided wrapper is:

```bash
./scripts/run_single_mechine.sh <epochs> <dataset> <num_gpus> [extra args...]
```

Example:

```bash
./scripts/run_single_mechine.sh 50 REDDIT 4 \
  --sub-chain-num 2 \
  --sync-round 4 \
  --sub-chain-partition metis \
  --in-batch-finetune \
  --mini-batch-split 4 \
  --critical-send-optim \
  --critical-recv-optim
```

The wrapper simply forwards extra arguments to `scripts/pipeTrain3.py`.

## Important Arguments

### Partitioning and sub-chains

- `--sub-chain-num`: number of parallel sub-chains
- `--sync-round`: batches per synchronization window
- `--sub-chain-partition {metis,sequential}`: topology-aware or sequential partitioning
- `--sub-chain-window-policy {fixed,greedy_topn}`: window construction policy
- `--sub-chain-window-threshold`
- `--sub-chain-window-topk`

### Intra-batch memory refinement

- `--in-batch-finetune`: enable refinement inside the batch
- `--transfer-finetune`: alternative refinement path for transferred memories
- `--avg-finetune`: average refined transferred memories
- `--mini-batch-split`: number of micro-batches inside each large batch

Constraints in the current code:

- `--in-batch-finetune` and `--transfer-finetune` cannot be enabled together
- `--avg-finetune` requires `--transfer-finetune`

### Critical-path optimization

- `--critical-send-optim`
- `--critical-recv-optim`
- `--thread-overlap`
- `--thread-overlap-sample`
- `--thread-overlap-memory-send`
- `--pre-computing-memory`

Constraint in the current code:

- `--critical-send-optim` requires `--thread-overlap`

### General training options

- `--data`
- `--epoch`
- `--batch-size`
- `--lr`
- `--num-workers`
- `--cache`
- `--edge-cache-ratio`
- `--node-cache-ratio`
- `--gnn-type`

## Direct Torchrun Example

If you prefer calling `torchrun` directly:

```bash
cd scripts
torchrun --master_port=29500 --nproc_per_node=4 pipeTrain3.py \
  --epoch 50 \
  --data REDDIT \
  --sub-chain-num 2 \
  --sync-round 4 \
  --sub-chain-partition metis \
  --in-batch-finetune \
  --mini-batch-split 4 \
  --critical-send-optim \
  --critical-recv-optim
```

Running from `scripts/` also matches the `../data` path currently used in `pipeTrain3.py`.

## Multi-Node Training

An experimental multi-node launcher is provided:

```bash
./scripts/run_multi_mechines.sh <epochs> <dataset> <gpus_per_node> <num_nodes>
```

Before using it, you need to set the following values in [scripts/run_multi_mechines.sh](./scripts/run_multi_mechines.sh):

- `NODERANK`
- `MASTERADDR`
- `MASTERPORT`

## Notes on Models

The paper evaluates representative memory-based TGNN variants including TGN, JODIE, and APAN. In this repository, the training path is organized around the unified [modules/tgnn.py](./modules/tgnn.py) implementation, and the runtime script exposes `--gnn-type` for switching updater and embedding behavior.

## Citation

If you use this repository, please cite the DepBloom paper.
