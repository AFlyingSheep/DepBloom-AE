from common import Experiment, DATA, MODELS, spatial


def main():
    exp = Experiment(14)
    for data in DATA:
        for model in MODELS:
            for p in ("sequential", "metis"):
                exp.job(p, data, model, exp.batch(data, model, "ablation"), spatial(partition=p), method="depbloom")


if __name__ == "__main__":
    main()
