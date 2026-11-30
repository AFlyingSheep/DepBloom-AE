from timeline_summary import summarize
from common import Experiment, DATA, MODELS, CRITICAL, imr, spatial


def main():
    exp = Experiment(17)
    for data in DATA:
        for model in MODELS:
            for label, cp in (("off", ()), ("on", CRITICAL)):
                exp.job(label, data, model, exp.cfg["fig12_depbloom_batch"]["A100"][data], spatial() + imr() + cp, method="depbloom")
                summarize(exp, data, model, label)


if __name__ == "__main__":
    main()
