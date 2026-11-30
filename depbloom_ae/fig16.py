from common import Experiment, DATA, PIPE, imr


def main():
    exp = Experiment(16)
    for data in DATA:
        for method in ("PRES", "PRISM"):
            options = ("--prism-chunk-size", "1024") if method == "PRISM" and data == "WIKI_TALK" else ()
            exp.job(method, data, "TGN", 600, options, method=method, gpus=1)
        exp.job("IMR4", data, "TGN", 600, PIPE + imr(), gpus=1, reference_metrics=True, method="depbloom")


if __name__ == "__main__":
    main()
