"""Shared launch and recording utilities for the DepBloom figure experiments."""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import sys
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(os.environ.get("DEPBLOOM_ROOT", Path(__file__).resolve().parents[1])).resolve()
DATA = ("WIKI", "REDDIT", "WIKI_TALK")
MODELS = ("TGN", "APAN", "JODIE")
PIPE = ("--sub-chain-num", "1", "--sync-round", "1", "--sub-chain-partition", "sequential")
CRITICAL = ("--critical-recv-optim", "--critical-send-optim")


def spatial(chains=2, rounds=4, partition="metis"):
    return ("--sub-chain-num", str(chains), "--sync-round", str(rounds),
            "--sub-chain-window-policy", "fixed", "--sub-chain-partition", partition)


def imr(chunks=4):
    return ("--in-batch-finetune", "--mini-batch-split", str(chunks))


class Experiment:
    def __init__(self, number):
        parser = argparse.ArgumentParser(description=f"Run the experiments for Figure {number}.")
        parser.add_argument("--dry-run", action="store_true", help="print commands without starting jobs")
        parser.add_argument("--config", type=Path, default=Path(__file__).with_name("settings.json"))
        if number == 12:
            parser.add_argument("--platform", choices=("A100", "RTX4090"), help="default: detect visible GPU")
        if number == 13:
            parser.add_argument("--part", choices=["all", "single", "multi"], default="all")
        self.args = parser.parse_args()
        self.cfg = json.loads(self.args.config.read_text(encoding="utf-8"))
        self.number = number
        self.out = ROOT / "ae-results" / f"fig{number:02d}-preview"
        if not self.args.dry_run:
            self.out.parent.mkdir(exist_ok=True)
            self.out = Path(tempfile.mkdtemp(prefix=f"fig{number:02d}-", dir=self.out.parent))
            print(self.out, flush=True)
        self.hosts = []

    def batch(self, data, model, method):
        values = self.cfg["batch_sizes"]
        return values.get(f"{data}/{model}/{method}", values[method])

    def job(self, label, data, model, batch, options=(), *, method="pipe", gpus=8,
            profile=False, nodes=1, reference_metrics=False, extended=False, diagnose=True):
        tag = f"{data}-{model}-{label}"
        autograd_setting = "DEPBLOOM_DISABLE_AUTOGRAD_MT=" + ("1" if method == "depbloom" else "0")
        epochs = self.cfg["epochs"][data]
        root = ROOT
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS="8", PYTHONHASHSEED="42", CUBLAS_WORKSPACE_CONFIG=":4096:8")
        env["DEPBLOOM_AE_FIGURE"] = str(self.number) if diagnose else ""
        if self.number in (17, 19):
            env["DEPBLOOM_AE_TIMELINE"] = str(self.out / (tag + ".timeline.csv"))
        if self.number == 16:
            env["CUDA_VISIBLE_DEVICES"] = env.get("AE_SINGLE_GPU", env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
            env["PYTHON_GIL"] = "1"
        if reference_metrics:
            env["PIPETGL_REFERENCE_METRICS"] = "1"
        if method in ("PRES", "PRISM"):
            refs = Path(env.get("BENCHMARK_REFERENCE_ROOT", ROOT / "artifacts/reference_baselines"))
            key = "pres_env" if method == "PRES" else "prism_env"
            python = Path(self.cfg[key]) / "bin/python"
            if method == "PRISM":
                env["PYTHONPATH"] = os.pathsep.join([str(refs / "prism-deps"), env.get("PYTHONPATH", "")])
            cmd = [python, "scripts/run_reference_baseline.py", "--"+method, "--epoch", epochs,
                   "--data", data, "--batch-size", batch, "--seed", 42, "--reference-root", refs,
                   "--run-dir", self.out / tag, *options]
        else:
            dtdg = model in ("TGAT", "DySAT")
            if method in ("dist1", "dist2"):
                root = (ROOT / self.cfg["baseline_root"]).resolve()
                entry = "baseline/minibatch2_parallelism.py" if method == "dist1" else "baseline/epoch2_parallelism.py"
                arch = model if dtdg else "TGN"
            else:
                if dtdg or extended or nodes > 1:
                    root = (ROOT / self.cfg["extended_root"]).resolve()
                entry = "scripts/pipeTrain3.py"
                arch = model if dtdg else "TGNN"
            launch = ["torchrun", "--standalone", f"--nproc-per-node={gpus}"]
            cmd = [*launch, entry, "--epoch", epochs, "--model", arch, "--gnn-type", model,
                   "--data", data, "--batch-size", batch, "--seed", 42, "--lr", 0.0001,
                   "--num-workers", 0, "--snapshot-time-window", 10000 if model == "DySAT" else 0,
                   "--log-name", str(self.out / (tag + ".trainer.log")), *options]
            if method in ("pipe", "depbloom") and dtdg:
                cmd.extend(["--safe-stateless-io", "--no-thread-overlap-sample"])
            if reference_metrics:
                refs = Path(env.get("BENCHMARK_REFERENCE_ROOT", ROOT / "artifacts/reference_baselines"))
                extension = env.get("BENCHMARK_PIPETGL_EXTENSION", str(refs / "gnnflow-rebuild/module"))
                env["PYTHONPATH"] = os.pathsep.join([extension, env.get("PYTHONPATH", "")])
                cmd[0] = str(Path(self.cfg["pres_env"]) / "bin/torchrun")
            if nodes > 1:
                training_args = list(map(str, cmd[len(launch):] + ["--inter-node-memory-parallel"]))
                self.distributed(tag, root, nodes, gpus, training_args, autograd_setting)
                return
            if profile:
                cmd = ["nsys", "profile", "--trace=cuda,nvtx,osrt", "-o", self.out / tag, *cmd]
        cmd = ["env", autograd_setting, *map(str, cmd)]
        print(f"[{tag}] (cd {shlex.quote(str(root))} && {shlex.join(cmd)})", flush=True)
        if self.args.dry_run:
            return
        with (self.out / (tag + ".stdout")).open("x") as log:
            subprocess.run(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    def distributed(self, tag, root, nodes, gpus, args, autograd_setting):
        """Start one torchrun agent per host from the controller on host zero."""
        hosts = self.hosts[:nodes]
        torchrun = shutil.which("torchrun") or str(Path(sys.executable).with_name("torchrun"))
        commands = []
        for rank, host in enumerate(hosts):
            command = ["env", autograd_setting, torchrun, f"--nnodes={nodes}", f"--nproc-per-node={gpus}",
                       f"--node-rank={rank}", f"--master-addr={hosts[0]}",
                       f"--master-port={self.cfg['master_port']}", *args]
            if rank:
                # Noninteractive SSH does not inherit the controller's active environment.
                inherited = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "PYTHONPATH",
                             "CUDA_VISIBLE_DEVICES", "PYTHON_GIL") if k in os.environ}
                variables = [f"{k}={v}" for k, v in inherited.items()]
                command = ["ssh", "-o", "BatchMode=yes", host,
                           f"cd {shlex.quote(str(root))} && exec " +
                           shlex.join(["env", *variables, "OMP_NUM_THREADS=8",
                                       "CUBLAS_WORKSPACE_CONFIG=:4096:8", "PYTHONHASHSEED=42", *command])]
            commands.append(command)
            print(f"[{tag} rank={rank}] {shlex.join(command)}", flush=True)
        if self.args.dry_run:
            return
        env = dict(os.environ, OMP_NUM_THREADS="8", CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONHASHSEED="42")
        processes = []
        with ExitStack() as stack:
            try:
                for rank, command in enumerate(commands):
                    log = stack.enter_context((self.out / f"{tag}-rank{rank}.stdout").open("x"))
                    processes.append(subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT))
                while True:
                    codes = [proc.poll() for proc in processes]
                    if any(code not in (None, 0) for code in codes):
                        raise RuntimeError(f"{tag}: distributed agents exited with {codes}")
                    if all(code == 0 for code in codes):
                        break
                    time.sleep(1)
            finally:
                for proc in processes:
                    if proc.poll() is None:
                        proc.terminate()
                for proc in processes:
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
