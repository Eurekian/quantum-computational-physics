# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import sys, os, time, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import production as P


def main():
    t0 = time.time()
    metas = P.run_grid(workers=8, extra_tc=True, densify=False)
    print("tasks", len(metas), "elapsed %.1fs" % (time.time() - t0))
    rows = list(csv.DictReader(open(os.path.join(P.RESULTS, "summary.csv"))))
    print("summary rows", len(rows))
    for r in rows:
        print(r["L"], r["T"], "u", r["u"], "Cv", r["Cv"], "absm", r["absm"],
              "chi", r["chi"], "tauE", r["tau_E"], "tauM", r["tau_absm"])


if __name__ == "__main__":
    main()
