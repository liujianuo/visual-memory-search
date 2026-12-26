import csv

import numpy as np


def read(mode):
    with open(f"results/queries_{mode}.csv", newline="") as f:
        return list(csv.DictReader(f))


full, tiled = read("full"), read("tiled")
assert [r["query"] for r in full] == [r["query"] for r in tiled], "Rerun metrics.py for both modes"

metrics = {
    "R@1": lambda ranks: ranks <= 1,
    "R@5": lambda ranks: ranks <= 5,
    "MRR": lambda ranks: 1 / ranks,
}
rng = np.random.default_rng(0)

for group in ["object", "room", "all"]:
    rows = [i for i, r in enumerate(full) if group in (r["type"], "all")]
    targets = sorted({full[i]["target"] for i in rows})
    members = [[i for i in rows if full[i]["target"] == t] for t in targets]
    # resample whole targets, using the same draws for both methods
    draws = [np.concatenate([members[j] for j in rng.integers(len(targets), size=len(targets))])
             for _ in range(10000)]
    print(f"\n{group}: {len(rows)} queries, {len(targets)} targets")

    for name, score in metrics.items():
        a = score(np.array([int(r["rank"]) for r in full])).astype(float)
        b = score(np.array([int(r["rank"]) for r in tiled])).astype(float)
        for label, values in [("full", a), ("tiled", b), ("tiled-full", b - a)]:
            boot = [values[d].mean() for d in draws]
            low, high = np.percentile(boot, [2.5, 97.5])
            print(f"  {name:4} {label:10} {values[rows].mean():+.2f}  [{low:+.2f}, {high:+.2f}]")