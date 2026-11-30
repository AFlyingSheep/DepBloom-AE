from common import Experiment, MODELS, PIPE, imr


def main():
    exp = Experiment(15)
    for data in ("WIKI", "REDDIT"):
        for model in MODELS:
            for label, b, options in (("SB", 600, PIPE), ("LB", 2400, PIPE), ("IMR4", 2400, PIPE + imr())):
                exp.job(label, data, model, b, options, method="depbloom")


if __name__ == "__main__":
    main()
