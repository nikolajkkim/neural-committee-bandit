import numpy as np
import argparse, json, time
from pathlib import Path
from ncb.nb1 import NB1

K = 7
D = 94
GAMMA = 0.005
DRIFT_EVERY = 500_000
H_GRID = [1, 5, 25, 50, 100]
LR_GRID = [0.01, 0.1, 1.0]
LAST_N = 100_000  

def stream(y, T, K=7, drift = 500000, seed=67):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    for t in range(T):
        i = order[t % len(y)]
        yield t, i, (y[i] + (t // drift)) % K

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--T", type=int, required=True)
    p.add_argument("--H", type=int, choices=H_GRID, required=True)
    p.add_argument("--lr", type=float, choices=LR_GRID, required=True)
    p.add_argument("--seed", type=int, default=67)
    p.add_argument("--no_iw", action="store_true")
    p.add_argument("--out", default="results/raw")
    args = p.parse_args()

    d = np.load("data/covtype_binned.npz")
    idx, y = d["idx"], d["y"]

    algo = NB1(K=K, H=args.H, D=D, lr=args.lr, gamma=GAMMA, seed=args.seed, iw=not args.no_iw)
    rewards = np.zeros(args.T, dtype=np.uint8)
    
    t0 = time.time()
    for t, i, label in stream(y, args.T, K=K, drift=DRIFT_EVERY, seed=args.seed):
        arm = algo.select(idx[i])
        r = int(arm == label)
        algo.update(arm, r)
        rewards[t] = r
        if (t + 1) % 50_000 == 0:
            print(f"t={t+1:>9,}  acc(last 50k)={rewards[t-49_999:t+1].mean():.3f}  "
                  f"{(t+1)/(time.time()-t0):,.0f} steps/s", flush=True)

    n = min(LAST_N, args.T)
    print(f"classification rate on last {n:,} predictions: {rewards[-n:].mean():.3f}")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = Path(args.out) / f"nb1_T{args.T}_H{args.H}_lr{args.lr}_seed{args.seed}_iw{not args.no_iw}.npz"
    np.savez_compressed(path, rewards=rewards, config=json.dumps(vars(args) | {"gamma": GAMMA}))
    print("saved", path)


if __name__ == "__main__":
    main()