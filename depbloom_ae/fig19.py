from timeline_summary import summarize
from common import Experiment, DATA, MODELS, CRITICAL, imr, spatial


def main():
    exp = Experiment(19)
    for data in DATA:
        for model in MODELS:
            exp.job("overhead", data, model, exp.batch(data, model, "dep"), spatial() + imr() + CRITICAL, method="depbloom")
            summarize(exp, data, model, "overhead")


if __name__ == "__main__":
    main()
