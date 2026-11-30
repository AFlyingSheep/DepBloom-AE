from common import Experiment, spatial


def main():
    exp = Experiment(5)
    from math import ceil

    b = exp.cfg["fig5_batch"]
    for data in ("REDDIT", "WIKI_TALK"):
        for chains in (2, 4, 8):
            for strategy in ("sequential", "metis"):
                exp.job(f"a-{chains}-{strategy}", data, "TGN", b, spatial(chains, 4, strategy), method="depbloom")
        for window in (150000, 300000, 600000, "full"):
            if window == "full":
                rounds = ceil(exp.cfg["train_events"][data] / (8 * b))
            else:
                rounds, rem = divmod(window, 8 * b)
                if rem:
                    raise ValueError("Figure 5 requires exact event windows; adjust fig5_batch.")
            exp.job(f"b-{window}", data, "TGN", b, spatial(rounds=rounds), method="depbloom")


if __name__ == "__main__":
    main()
