# DepBloom Artifact Evaluation Guide

## Experimental Setup

The single-node experiments use either eight NVIDIA A100 GPUs or eight NVIDIA GeForce RTX 4090 GPUs. Section 5.1 of the paper describes the software environment. The training scripts read the datasets from `../data` relative to the repository root.

## Running the Experiments

| Figure | Command | Experiment |
| --- | --- | --- |
| 12 | `python depbloom_ae/fig12.py` | Run once on each platform (A100 and RTX 4090). Each run evaluates four methods across four datasets and five models, for a total of 80 configurations per platform. |
| 13 | `python depbloom_ae/fig13.py` | Evaluate APAN on WIKI-TALK and GDELT. Measure single-node scaling with 2, 4, and 8 GPUs, and multi-node scaling with 1, 2, and 3 nodes. |
| 14 | `python depbloom_ae/fig14.py` | Compare sequential and topology-aware partitioning across three models and three datasets. Keep the number of subchains and the synchronization interval fixed. |
| 15 | `python depbloom_ae/fig15.py` | Compare small batches (SB, 600 events), large batches (LB, 2,400 events), and large batches with four-chunk intra-batch memory refinement (LB+IMR(4)) on WIKI and REDDIT. Record validation loss and training time. |
| 16 | `python depbloom_ae/fig16.py` | Run PRES, PRISM, and DepBloom on a single RTX 4090 using TGN and a batch size of 600. Enable only IMR(4) in DepBloom. |
| 17 | `python depbloom_ae/fig17.py` | Run on eight A100 GPUs with critical-path send and receive optimizations disabled, then enabled. Record the time spent in synchronization, memory updates, and other operations in each epoch. |
| 18 | `python depbloom_ae/fig18.py` | (a) For each of five batch sizes, run with IMR disabled and with 2, 4, and 8 refinement chunks. (b) Compare the reference configuration with windows of 40,000, 80,000, 160,000, and 320,000 events. |
| 19 | `python depbloom_ae/fig19.py` | For three datasets and three models, measure the time spent constructing partitions, performing IMR during training, and executing the remaining training operations. |

## Outputs and Metrics

Each run creates a separate directory under `ae-results/figNN-*/` in the main repository. Each configuration produces a `.stdout` file. When the trainer writes a separate log, it saves a `.trainer.log` file in the same directory. Experiments that use Nsight Systems also produce a `.nsys-rep` timeline. Each figure script runs the experiment and collects the raw measurements. The table below gives the metrics used in each figure and the corresponding results reported in the paper.

| Figure | Metrics | Results reported in the paper |
| --- | --- | --- |
| 12 | Speedup over DistTGL1 for the same platform, dataset, and model, and average precision (AP) for each method. | DepBloom achieves a mean AP of 97.6%. |
| 13 | Aggregate throughput on a single node and per-node throughput in multi-node runs. | With three nodes, aggregate throughput reaches 2.83× the single-node throughput on WIKI-TALK and 2.85× on GDELT. |
| 14 | AP with partitioning disabled and enabled, and speedup over the configuration with partitioning disabled. | Mean AP increases from 91.24% to 93.02%. |
| 15 | Validation loss normalized to SB and training speedup over SB. | Mean normalized validation loss is 1.00 for SB, 1.32 for LB, and 1.03 for LB+IMR(4). |
| 16 | Training time normalized to DepBloom and AP for each method. | DepBloom achieves mean speedups of 5.65× over PRES and 4.84× over PRISM. |
| 17 | Per-epoch time spent in synchronization, critical-path memory updates, and remaining operations. | Mean speedup is 1.11× on WIKI, 1.22× on REDDIT, and 1.34× on WIKI-TALK. |
| 18 | Training loss and speedup relative to the W/O configuration at the same batch size on the same dataset. | In Figure 18(a), mean normalized training loss is 0.86 for IMR(2), 0.80 for IMR(4), and 0.76 for IMR(8). |
| 19 | One-time preprocessing cost and cumulative IMR overhead across all epochs, each as a percentage of total time. | Preprocessing accounts for 0.46% of total time on average, and IMR accounts for 3.75%. |
