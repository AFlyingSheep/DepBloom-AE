from common import Experiment, PIPE, imr, spatial


def main():
    exp = Experiment(18)
    model = exp.cfg["fig18_model"]
    bound_batch = exp.cfg["fig18_bound_batch"]
    windows = (40000, 80000, 160000, 320000)
    if any(n % (8 * bound_batch) for n in windows):
        raise ValueError("Figure 18b requires exact event windows; adjust fig18_bound_batch.")
    for data in ("WIKI", "REDDIT"):
        for b in (600, 1200, 2400, 4800, 6000):
            for chunks in (0, 2, 4, 8):
                options = PIPE + imr(chunks) if chunks else PIPE
                exp.job(f"a-bs{b}-imr{chunks}", data, model, b, options, method="depbloom")
    for data in ("REDDIT", "WIKI_TALK"):
        exp.job("b-off", data, model, bound_batch, PIPE, method="depbloom")
        for n in windows:
            exp.job(f"b-{n}", data, model, bound_batch, spatial(rounds=n // (8 * bound_batch)), method="depbloom")


if __name__ == "__main__":
    main()
