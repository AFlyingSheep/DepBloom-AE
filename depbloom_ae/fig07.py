from common import Experiment, DATA, PIPE


def main():
    exp = Experiment(7)
    for data in DATA:
        exp.job("unified", data, "TGN", exp.batch(data, "TGN", "pipe"), PIPE, profile=True, diagnose=False)
        exp.job("urgency", data, "TGN", exp.batch(data, "TGN", "pipe"), PIPE, profile=True)


if __name__ == "__main__":
    main()
