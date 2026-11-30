"""Reduce DepBloom stage timers to one row per figure configuration (seconds)."""
import csv
import re
from math import isfinite
from statistics import mean


def epoch_rows(path, ranks):
    """Each completed epoch contributes one timeline row per rank."""
    header = None
    epoch = {}
    with path.open(newline="") as stream:
        for row in csv.reader(stream):
            if not row or len(row) == 1:
                continue
            if row[0] == "process_id":
                header = row
                continue
            if header is None or len(row) != len(header):
                raise ValueError(f"Malformed timeline row in {path}")
            rank = int(row[0])
            if not 0 <= rank < ranks or rank in epoch:
                raise ValueError(f"Unexpected rank {rank} in {path}")
            epoch[rank] = dict(zip(header[1:], map(float, row[1:])))
            if len(epoch) == ranks:
                # Use all stage durations from the same rank as the epoch wall time.
                yield max(epoch.values(), key=lambda item: item["all_time"])
                epoch.clear()
    if epoch:
        raise ValueError(f"Incomplete final epoch in {path}")


def metis_totals(path):
    totals = None
    with path.open(errors="replace") as stream:
        for line in stream:
            if "[MetisPartTiming]" in line:
                totals = {k: float(v) for k, v in re.findall(
                    r"\b(running_(?:pre_part|part|post_part|total))=([\d.]+)s", line)}
    if totals is None or len(totals) != 4:
        raise ValueError(f"Missing cumulative METIS timers in {path}")
    return totals


def summarize(exp, data, model, label):
    if exp.args.dry_run:
        return
    tag = f"{data}-{model}-{label}"
    rows = list(epoch_rows(exp.out / (tag + ".timeline.csv"), 8))
    if not rows or not all(isfinite(row["all_time"]) and row["all_time"] > 0 for row in rows):
        raise ValueError(f"Missing or invalid epoch times for {tag}")
    result = dict(dataset=data, model=model, configuration=label, epochs=len(rows))
    if exp.number == 17:
        elapsed = mean(row["all_time"] for row in rows)
        sync = mean(row["memory_send_join"] + row["memory_recv"] + row["memory_recv_post_processing"]
                    for row in rows)
        update = mean(row["memory_update"] for row in rows)
        result.update(epoch_seconds=elapsed, memory_sync_seconds=sync, memory_update_seconds=update,
                      other_seconds=elapsed - sync - update)
    else:
        metis = metis_totals(exp.out / (tag + ".stdout"))
        preprocess = metis["running_total"]
        elapsed = sum(row["all_time"] for row in rows)
        refinement = sum(row["refinement_seconds"] for row in rows)
        total = preprocess + elapsed
        result.update(pre_part_seconds=metis["running_pre_part"], part_seconds=metis["running_part"],
                      post_part_seconds=metis["running_post_part"], preprocessing_seconds=preprocess,
                      refinement_seconds=refinement, training_seconds=elapsed - refinement, total_seconds=total,
                      preprocessing_pct=100 * preprocess / total, refinement_pct=100 * refinement / total,
                      training_pct=100 * (elapsed - refinement) / total)
    dest = exp.out / "summary.csv"
    new = not dest.exists()
    with dest.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result))
        if new:
            writer.writeheader()
        writer.writerow(result)
