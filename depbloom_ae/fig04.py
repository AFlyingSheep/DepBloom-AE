from common import Experiment, MODELS, PIPE


def main():
    exp = Experiment(4)
    for model in MODELS:
        for b in (1600, 3200, 6000):
            exp.job(f"bs{b}", "WIKI_TALK", model, b, PIPE)


if __name__ == "__main__":
    main()
