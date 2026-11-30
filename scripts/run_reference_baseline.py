"""Use the authors' trainers with PipeTGL's chronological data splits."""

import argparse
import faulthandler
import json
import os
from pathlib import Path
import random
import runpy
import signal
import subprocess
import sys
import time


REFERENCES = {
    "PRES": ("benchmark_pres_upstream", "c97e0a039b15373e6c573a7edfd253b371942bea"),
    "PRISM": ("benchmark_prism_upstream", "a7b940f3f397ecf04c433c388cf53be25cb8c296"),
}


def emit(method, args, epoch, count, seconds, loss, validation):
    row = dict(method=method, dataset=args.dataset, epoch=epoch,
               batch_size=args.batch_size, seed=args.seed, gpus=1,
               events=count, train_seconds=seconds, events_per_second=count / seconds,
               native_train_loss=float(loss),
               scenario="stress" if (args.stress_neighbors or args.stress_cpu_threads
                                      or args.stress_step_delay_ms) else "reference",
               stress_neighbors=args.stress_neighbors,
               stress_cpu_threads=args.stress_cpu_threads,
               stress_step_delay_ms=args.stress_step_delay_ms,
               prism_chunk_size=args.prism_chunk_size if method == "PRISM" else None,
               **validation)
    print("BENCHMARK_EPOCH " + json.dumps(row, allow_nan=False), flush=True)


def load_data(path):
    import numpy as np
    import pandas as pd

    edges = pd.read_csv(path / "edges.csv", index_col=0)
    src = edges.src.to_numpy(dtype=np.int64)
    dst = edges.dst.to_numpy(dtype=np.int64)
    times = edges.time.to_numpy(dtype=np.float64)
    split = edges.ext_roll.to_numpy()
    ids = edges.index.to_numpy(dtype=np.int64)
    if (np.any(times[1:] < times[:-1]) or np.any(split[1:] < split[:-1])
            or set(np.unique(split)) != {0, 1, 2} or np.any(ids < 0)):
        raise ValueError("Expected ordered PipeTGL events and contiguous ext_roll splits")
    edge_path = path / "edge_features.npy"
    node_path = path / "node_features.npy"
    edge = np.load(edge_path, mmap_mode="r") if edge_path.exists() else None
    node = np.load(node_path, mmap_mode="r") if node_path.exists() else None
    if edge is not None and ids.max() >= len(edge):
        raise ValueError("Event IDs do not index the edge feature table")
    return src, dst, times, ids, split, node, edge


class BinaryMetrics:
    def __init__(self):
        self.pos = []
        self.neg = []

    def add(self, pos, neg):
        self.pos.extend(pos.reshape(-1).tolist())
        self.neg.extend(neg.reshape(-1).tolist())

    def summary(self, threshold):
        import numpy as np
        from sklearn.metrics import average_precision_score, roc_auc_score

        scores = np.concatenate([self.pos, self.neg])
        labels = np.repeat([1, 0], [len(self.pos), len(self.neg)])
        correct_label_probability = np.where(labels, scores, 1 - scores)
        bce = -np.log(np.clip(correct_label_probability, 1e-12, 1)).mean()
        return dict(val_ap=float(average_precision_score(labels, scores)),
                    val_auc=float(roc_auc_score(labels, scores)),
                    val_accuracy=float(np.mean((scores >= threshold) == labels)),
                    val_bce=float(bce))


def run_pres(args, folder, arrays):
    import logging
    import pickle

    import numpy as np
    import torch
    from evaluation import evaluation
    from utils import data_processing

    src, dst, times, ids, split, node, edge = arrays
    memory_dim = max(172, 0 if node is None else node.shape[1])
    if node is None:
        node = np.zeros((max(src.max(), dst.max()) + 1, memory_dim), dtype=np.float32)
    elif node.shape[1] < memory_dim:
        node = np.pad(node, ((0, 0), (0, memory_dim - node.shape[1])))
    if edge is None:
        edge = np.zeros((ids.max() + 1, 1), dtype=np.float32)
    # The author's neighbor finder reserves node zero and edge zero for padding.
    node = np.pad(node, ((1, 0), (0, 0)))
    edge = np.pad(edge, ((1, 0), (0, 0)))
    src, dst, ids = src + 1, dst + 1, ids + 1

    def subset(mask):
        return data_processing.Data(src[mask], dst[mask], times[mask],
                                    ids[mask], np.zeros(int(mask.sum())))

    train, val, test = (subset(split == k) for k in range(3))
    train_nodes = np.union1d(train.sources, train.destinations)
    unseen = ~np.isin(src, train_nodes) | ~np.isin(dst, train_nodes)
    data = (node, edge, subset(np.ones(len(src), dtype=bool)), train, val, test,
            subset((split == 1) & unseen), subset((split == 2) & unseen))
    data_processing.get_data = lambda *unused, **options: data
    latest = {}

    @torch.no_grad()
    def evaluate(model, negative_edge_sampler, data, n_neighbors, batch_size=None):
        model.eval()
        negative_edge_sampler.reset_random_state()
        metrics = BinaryMetrics()
        size = batch_size or args.batch_size
        rng = np.random.RandomState(0)
        destinations = np.unique(dst)
        for start in range(0, len(data.sources), size):
            sl = slice(start, start + size)
            if data is val:
                negatives = destinations[rng.randint(len(destinations), size=len(data.sources[sl]))]
            else:
                _, negatives = negative_edge_sampler.sample(len(data.sources[sl]))
            pos, neg = model.compute_edge_probabilities(
                data.sources[sl], data.destinations[sl], negatives, data.timestamps[sl],
                data.edge_idxs[sl], n_neighbors)
            metrics.add(pos.cpu().numpy(), neg.cpu().numpy())
        scores = metrics.summary(0.5) if metrics.pos else dict(val_ap=0.0, val_auc=0.0)
        if data is val:
            latest.update(scores)
        return scores["val_ap"], scores["val_auc"]

    class EpochReports(logging.Handler):
        def emit(self, record):
            if record.getMessage().startswith("Epoch mean loss:"):
                with Path("results/reference.pkl").open("rb") as file:
                    own_results = pickle.load(file)
                losses = own_results["train_losses"]
                emit("PRES", args, len(losses), len(train.sources),
                     own_results["epoch_times"][-1], losses[-1], latest)

    evaluation.eval_edge_prediction = evaluate
    logging.getLogger().addHandler(EpochReports())
    for name in ("log", "saved_checkpoints", "saved_models"):
        Path(name).mkdir(exist_ok=True)
    sys.argv = [str(folder / "train.py"), "--data", args.dataset, "--bs", str(args.batch_size),
                "--n_epoch", str(args.epochs), "--patience", str(args.epochs), "--prefix",
                "reference", "--memory_dim", str(memory_dim), "--use_memory", "--use_pres"]
    if args.stress_neighbors:
        sys.argv += ["--n_degree", str(args.stress_neighbors)]
    runpy.run_path(sys.argv[0], run_name="__main__")


def run_prism(args, folder, arrays):
    import importlib.util

    import numpy as np
    import torch
    from torch_geometric.data import TemporalData
    from torch_geometric.loader import TemporalDataLoader

    src, dst, times, ids, split, _, edge = arrays
    messages = (np.asarray(edge[ids], dtype=np.float32) if edge is not None
                else np.zeros((len(src), 1), dtype=np.float32))
    data = TemporalData(src=torch.from_numpy(src.copy()), dst=torch.from_numpy(dst.copy()),
                        t=torch.from_numpy(times.copy()), msg=torch.from_numpy(messages))
    train_size = int((split == 0).sum())
    destinations = np.unique(dst)

    class Negatives:
        def reset(self):
            self.rng = np.random.RandomState(0)

        def query_batch(self, source, destination, timestamps, split_mode):
            return destinations[self.rng.randint(len(destinations), size=(len(source), 1))]

    class Evaluator(BinaryMetrics):
        def eval(self, inputs):
            pos, neg = inputs["y_pred_pos"], inputs["y_pred_neg"]
            self.add(pos, neg)
            return {"mrr": float((1 + (neg > pos).sum() + 0.5 * (neg == pos).sum()) ** -1.0)}

    spec = importlib.util.spec_from_file_location("prism_reference", folder / "main.py")
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    memory_type = main.DAATGNMemory

    class ReferenceTGNMemory(memory_type):
        def __init__(self, *positional, **keywords):
            super().__init__(*positional, **keywords)
            # Preserve fractional timestamps from the local dataset.
            self.last_update = self.last_update.to(dtype=data.t.dtype)

        def mem_graph(self, ei_src, ei_dst, pos_src, pos_dst):
            # Evaluation batches live on the host. The author CUDA kernel
            # dereferences every input on the device.
            return super().mem_graph(ei_src, ei_dst, pos_src.to(ei_src.device),
                                     pos_dst.to(ei_src.device))

    main.DAATGNMemory = ReferenceTGNMemory
    negatives = Negatives()
    evaluator = Evaluator()
    main.read_data = lambda *unused, **options: {
        "data": data, "train_length": train_size, "metric": "mrr",
        "neg_sampler": negatives, "evaluator": evaluator,
        **{f"{label}_dataloader": TemporalDataLoader(data[torch.from_numpy(split == k)],
                                                   batch_size=args.batch_size)
           for k, label in enumerate(("train", "val", "test"))},
    }
    train_impl, eval_impl = main.actrain, main.test
    epochs = []

    def train(targs, max_seen):
        from time import perf_counter

        torch.cuda.synchronize()
        start = perf_counter()
        loss, last = train_impl(targs, max_seen)
        torch.cuda.synchronize()
        epochs.append((perf_counter() - start, loss))
        return loss, last

    def evaluate(targs, max_seen, split_mode):
        negatives.reset()
        evaluator.pos.clear()
        evaluator.neg.clear()
        score, last = eval_impl(targs, max_seen, split_mode)
        if split_mode == "val":
            seconds, loss = epochs[-1]
            emit("PRISM", args, len(epochs), train_size, seconds, loss,
                 evaluator.summary(0.5))
        return score, last

    main.actrain, main.test = train, evaluate
    # Keep artifacts in the run directory rather than writing into the checkout.
    main.__file__ = str(Path.cwd() / "main.py")
    sys.argv = [str(folder / "main.py"), "--data", args.dataset, "--bs", str(args.batch_size),
                "--num_epoch", str(args.epochs), "--seed", str(args.seed), "--val_neg", "1",
                "--chunk_size", str(args.prism_chunk_size)]
    if args.stress_neighbors:
        sys.argv += ["--k_value", str(args.stress_neighbors)]
    main.main()


def main():
    faulthandler.enable()
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for method in REFERENCES:
        mode.add_argument("--" + method, dest="method", action="store_const", const=method)
    parser.add_argument("--data", dest="dataset", choices=("WIKI", "REDDIT", "WIKI_TALK"), required=True)
    parser.add_argument("--epoch", dest="epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("../data"))
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stress-neighbors", type=int, choices=range(1, 10),
                        help="Run a separate reduced-neighbor ablation")
    parser.add_argument("--stress-cpu-threads", type=int, choices=range(1, 8),
                        help="Limit Torch and OpenMP threads in a separate stress run")
    parser.add_argument("--stress-step-delay-ms", type=int, default=0,
                        help="Explicit synthetic host wait per optimizer step")
    parser.add_argument("--prism-chunk-size", type=int, default=256,
                        help="Size of the author's PRISM temporal index chunks")
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.prism_chunk_size) < 1:
        parser.error("batch size, epochs and chunk size must be positive")
    if not 0 <= args.stress_step_delay_ms <= 1000:
        parser.error("synthetic wait must be between 0 and 1000 ms")
    name, revision = REFERENCES[args.method]
    folder = (args.reference_root / name).resolve()
    actual = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"],
                                     text=True).strip()
    if actual != revision:
        parser.error(f"{args.method} checkout is {actual}, expected {revision}")
    if args.stress_cpu_threads:
        os.environ["OMP_NUM_THREADS"] = str(args.stress_cpu_threads)
        os.environ["MKL_NUM_THREADS"] = str(args.stress_cpu_threads)
    import numpy as np
    import torch

    if args.stress_cpu_threads:
        torch.set_num_threads(args.stress_cpu_threads)
    if torch.cuda.device_count() != 1:
        parser.error("Expose exactly one GPU for the upstream reference trainers")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    arrays = load_data(args.data_root / args.dataset)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(args.run_dir)
    sys.path.insert(0, str(folder))
    run = {"PRES": run_pres, "PRISM": run_prism}[args.method]
    if args.stress_step_delay_ms:
        from torch.optim.optimizer import register_optimizer_step_pre_hook

        def wait_before_step(optimizer, positional, keywords):
            time.sleep(args.stress_step_delay_ms / 1000)

        with register_optimizer_step_pre_hook(wait_before_step):
            run(args, folder, arrays)
    else:
        run(args, folder, arrays)


if __name__ == "__main__":
    main()
