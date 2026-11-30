from common import Experiment, PIPE, CRITICAL, imr, spatial


def main():
    exp = Experiment(13)
    import os

    if exp.args.part in ("multi", "all"):
        exp.hosts = [h.strip() for h in os.environ.get("AE_HOSTS", "").split(",") if h.strip()]
        if exp.args.dry_run and not exp.hosts:
            exp.hosts = ["node0", "node1", "node2"]
        if len(exp.hosts) != 3 or len(set(exp.hosts)) != 3:
            raise SystemExit("Set AE_HOSTS to three distinct hostnames, controller first, or use --part single.")
    for data in ("WIKI_TALK", "GDELT"):
        model = "APAN"
        pipe = exp.batch(data, model, "pipe")
        dep = exp.batch(data, model, "dep")
        full = spatial() + imr() + CRITICAL
        if exp.args.part in ("single", "all"):
            for gpus in (2, 4, 8):
                exp.job(f"s-{gpus}-dist", data, model, exp.batch(data, model, "dist1"), method="dist1", gpus=gpus)
                exp.job(f"s-{gpus}-pipe", data, model, pipe, PIPE, gpus=gpus)
                exp.job(f"s-{gpus}-dep", data, model, dep, full, gpus=gpus, method="depbloom")
        if exp.args.part in ("multi", "all"):
            for nodes in (1, 2, 3):
                exp.job(f"n-{nodes}-pipe", data, model, pipe, PIPE, nodes=nodes, extended=True)
                exp.job(f"n-{nodes}-dep", data, model, dep, full, nodes=nodes, extended=True, method="depbloom")


if __name__ == "__main__":
    main()
