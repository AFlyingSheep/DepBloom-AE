from common import Experiment, PIPE, imr


def main():
    exp = Experiment(6)
    for data in ("WIKI", "REDDIT"):
        for label, b, options in (("SB", 1200, PIPE), ("LB", 4800, PIPE), ("IMR4", 4800, PIPE + imr())):
            exp.job(label, data, "TGN", b, options, method="depbloom" if label == "IMR4" else "pipe")


if __name__ == "__main__":
    main()
