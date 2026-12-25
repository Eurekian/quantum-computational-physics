import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import production as P


def main():
    t0 = time.time()
    metas = P.run_grid(workers=8, extra_tc=True, densify=True)
    print("done", len(metas), "elapsed %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
