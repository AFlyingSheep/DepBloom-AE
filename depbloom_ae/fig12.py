from common import Experiment, DATA, MODELS, PIPE, CRITICAL, imr, spatial


def main():
    exp = Experiment(12)
    platform = exp.args.platform
    if platform is None:
        import torch
        name = torch.cuda.get_device_name(0).upper().replace(" ", "")
        platform = next((p for p in exp.cfg["fig12_depbloom_batch"] if p in name), None)
        if platform is None:
            raise SystemExit(f"Unknown GPU {name}; specify --platform A100 or RTX4090.")
    batches = exp.cfg["fig12_depbloom_batch"][platform]
    for data in (*DATA, "GDELT"):
        for model in (*MODELS, "DySAT", "TGAT"):
            for method in ("dist1", "dist2"):
                exp.job(method, data, model, exp.batch(data, model, method), method=method)
            exp.job("PipeTGL", data, model, exp.batch(data, model, "pipe"), PIPE)
            exp.job("DepBloom", data, model, batches[data], spatial() + imr() + CRITICAL, method="depbloom")


if __name__ == "__main__":
    main()
