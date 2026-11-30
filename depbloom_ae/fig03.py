from common import Experiment, PIPE


def main():
    exp = Experiment(3)
    for gpus in (2, 4, 6, 8):
        b = exp.batch("WIKI_TALK", "TGN", "pipe")
        exp.job(f"{gpus}gpu", "WIKI_TALK", "TGN", b, PIPE, gpus=gpus, profile=True)


if __name__ == "__main__":
    main()
