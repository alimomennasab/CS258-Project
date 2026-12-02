# Latent factor model
# python feats.py --model latent --preset baseline
# python train.py --model latent --feat-dir features/latent/baseline
# python feats.py --model latent --preset numerical
# python train.py --model latent --feat-dir features/latent/numerical
# python feats.py --model latent --preset categorical
# python train.py --model latent --feat-dir features/latent/categorical
# python feats.py --model latent --preset tfidf
# python train.py --model latent --feat-dir features/latent/tfidf
#
# SVD++
# python feats.py --model svdpp --preset baseline
# python train.py --model svdpp --feat-dir features/svdpp/baseline
# python feats.py --model svdpp --preset numerical
# python train.py --model svdpp --feat-dir features/svdpp/numerical
# python feats.py --model svdpp --preset categorical
# python train.py --model svdpp --feat-dir features/svdpp/categorical
# python feats.py --model svdpp --preset tfidf
# python train.py --model svdpp --feat-dir features/svdpp/tfidf
#
# Latent factor model with timestamp
# python feats.py --model time --preset baseline
# python train.py --model time --feat-dir features/time/baseline
# python feats.py --model time --preset numerical
# python train.py --model time --feat-dir features/time/numerical
# python feats.py --model time --preset categorical
# python train.py --model time --feat-dir features/time/categorical
# python feats.py --model time --preset tfidf
# python train.py --model time --feat-dir features/time/tfidf

"""Train SVD, SVD++, or time SVD. Extra recipe features are w·x in the same SGD."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")
SKIP = {"user_id", "recipe_id", "rating_timestamp"}
PARAMS = ("bu", "bi", "p", "q", "y", "alpha", "w")


def mse(pred, y):
    return float(np.mean((np.clip(pred, 1, 5) - y) ** 2))


def load_split(feat_dir, split):
    ids = np.load(feat_dir / f"{split}_ids.npz")
    y = np.load(feat_dir / f"{split}_y.npy").astype(np.float64)
    date = ids["date"].astype(np.float64) if "date" in ids.files else np.zeros(len(y))
    return ids["u"].astype(np.int32), ids["i"].astype(np.int32), y, date


def extra_features(feat_dir, split, n_rows):
    path = feat_dir / "meta.json"
    if not path.exists():
        return sparse.csr_matrix((n_rows, 0))
    meta = json.loads(path.read_text())
    names = set(meta.get("side_blocks", [])) - SKIP
    blocks = [b for b in meta["blocks"] if b["name"] in names]
    if not blocks:
        return sparse.csr_matrix((n_rows, 0))
    X = sparse.load_npz(feat_dir / f"{split}_X.npz").tocsr()
    return sparse.hstack([X[:, b["start"]:b["stop"]] for b in blocks], format="csr")


def row_dot(extra, idx, w):
    a, b = extra.indptr[idx], extra.indptr[idx + 1]
    return 0.0 if a == b else float(w[extra.indices[a:b]].dot(extra.data[a:b]))


class Model:
    def __init__(self, lr=0.005, reg=0.02, lr_w=0.001, reg_w=None, lr_decay=0.95, seed=0):
        self.lr = lr
        self.reg = reg
        self.lr_w = lr_w
        self.reg_w = reg if reg_w is None else reg_w
        self.lr_decay = lr_decay
        self.rng = np.random.default_rng(seed)

    def implicit(self, u):
        a, b = self.hist.indptr[u], self.hist.indptr[u + 1]
        js = self.hist.indices[a:b]
        if js.size == 0:
            return np.zeros(self.q.shape[1]), js
        return self.y[js].sum(0) * self.nu[u], js

    def pred(self, u, i, t, impl, linear):
        return self.mu + self.bu[u] + self.bi[i] + self.q[i].dot(self.p[u] + impl) + self.alpha[u] * t + linear

    def predict(self, users, items, times, extra):
        out = np.empty(len(users))
        for n, (u, i) in enumerate(zip(users, items)):
            impl, _ = self.implicit(int(u))
            out[n] = self.pred(int(u), int(i), float(times[n]), impl, row_dot(extra, n, self.w))
        return np.clip(out, 1, 5)

    def snapshot(self):
        return {name: getattr(self, name).copy() for name in PARAMS}

    def restore(self, state):
        for name, value in state.items():
            setattr(self, name, value)

    def fit(self, u, i, r, hist, t, extra, val, n_factors=10, n_epochs=30, patience=3):
        n_users = int(max(u.max(), val[0].max(), hist.shape[0] - 1)) + 1
        n_items = int(max(i.max(), val[1].max(), hist.shape[1] - 1)) + 1
        k, scale = n_factors, 0.1
        self.mu = float(r.mean())
        self.bu, self.bi = np.zeros(n_users), np.zeros(n_items)
        self.p = self.rng.normal(0, scale, (n_users, k))
        self.q = self.rng.normal(0, scale, (n_items, k))
        self.y = self.rng.normal(0, scale, (n_items, k))
        self.alpha = np.zeros(n_users)
        self.w = np.zeros(extra.shape[1])
        self.hist = hist.tocsr()
        n = np.diff(self.hist.indptr).astype(float)
        self.nu = np.zeros_like(n)
        np.divide(1.0, np.sqrt(n), out=self.nu, where=n > 0)


        order = np.arange(len(u))
        best, best_mse, best_ep, wait, logs = self.snapshot(), np.inf, 0, 0, []
        for epoch in range(1, n_epochs + 1):
            t0 = time.time()
            self.rng.shuffle(order)
            sse = 0.0
            decay = self.lr_decay ** (epoch - 1)
            lr = self.lr * decay
            lr_w = self.lr_w * decay
            reg, reg_w = self.reg, self.reg_w
            for idx in tqdm(order, desc=f"epoch {epoch}", leave=False):
                uu, ii, rr, tt = int(u[idx]), int(i[idx]), r[idx], float(t[idx])
                impl, js = self.implicit(uu)
                pu, qi = self.p[uu].copy(), self.q[ii].copy()
                a, b = extra.indptr[idx], extra.indptr[idx + 1]
                cols, vals = extra.indices[a:b], extra.data[a:b]
                linear = 0.0 if a == b else float(self.w[cols].dot(vals))
                err = rr - self.pred(uu, ii, tt, impl, linear)
                sse += err * err
                self.bu[uu] += lr * (err - reg * self.bu[uu])
                self.bi[ii] += lr * (err - reg * self.bi[ii])
                self.p[uu] = pu + lr * (err * qi - reg * pu)
                self.q[ii] = qi + lr * (err * (pu + impl) - reg * qi)
                if js.size:
                    self.y[js] += lr * (err * self.nu[uu] * qi - reg * self.y[js])
                self.alpha[uu] += lr * (err * tt - reg * self.alpha[uu])
                if a != b:
                    self.w[cols] += lr_w * (err * vals - reg_w * self.w[cols])
            train_mse = sse / len(order)
            val_mse = mse(self.predict(*val[:2], val[3], val[4]), val[2])
            logs.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse})
            print(f"epoch {epoch:3d}  train {train_mse:.4f}  val {val_mse:.4f}  {time.time() - t0:.1f}s")
            if val_mse < best_mse - 1e-5:
                best, best_mse, best_ep, wait = self.snapshot(), val_mse, epoch, 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"early stop at epoch {epoch}; best val {best_mse:.4f} at epoch {best_ep}")
                    break
        self.restore(best)
        return logs, best_mse, best_ep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["latent", "svdpp", "time"])
    p.add_argument("--feat-dir", type=Path, default=ROOT / "features" / "svdpp" / "baseline")
    p.add_argument("--n-factors", type=int, default=10)
    p.add_argument("--n-epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--reg", type=float, default=0.02)
    p.add_argument("--lr-w", type=float, default=0.001)
    p.add_argument("--reg-w", type=float, default=None)
    p.add_argument("--lr-decay", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    u, i, y, date = {}, {}, {}, {}
    for split in SPLITS:
        u[split], i[split], y[split], date[split] = load_split(args.feat_dir, split)
    n_users = int(max(v.max() for v in u.values())) + 1
    n_items = int(max(v.max() for v in i.values())) + 1

    t = {s: np.zeros(len(y[s])) for s in SPLITS}
    if args.model == "time":
        mean, std = float(date["train"].mean()), float(date["train"].std()) or 1.0
        t = {s: (date[s] - mean) / std for s in SPLITS}

    hist = (
        sparse.load_npz(args.feat_dir / "history.npz")
        if args.model == "svdpp"
        else sparse.csr_matrix((n_users, n_items))
    )
    extra = {s: extra_features(args.feat_dir, s, len(y[s])) for s in SPLITS}

    model = Model(args.lr, args.reg, args.lr_w, args.reg_w, args.lr_decay, args.seed)
    logs, _, best_ep = model.fit(
        u["train"], i["train"], y["train"], hist, t["train"], extra["train"],
        val=(u["validation"], i["validation"], y["validation"], t["validation"], extra["validation"]),
        n_factors=args.n_factors, n_epochs=args.n_epochs, patience=args.patience,
    )
    val_hat = model.predict(u["validation"], i["validation"], t["validation"], extra["validation"])
    test_hat = model.predict(u["test"], i["test"], t["test"], extra["test"])
    print("val MSE", mse(val_hat, y["validation"]), "at epoch", best_ep)
    print("test MSE", mse(test_hat, y["test"]))

    np.save(args.feat_dir / "val_pred.npy", val_hat)
    np.save(args.feat_dir / "test_pred.npy", test_hat)
    (args.feat_dir / "train_log.json").write_text(json.dumps({
        "model": args.model, "best_val_mse": mse(val_hat, y["validation"]), "best_epoch": best_ep,
        "test_mse": mse(test_hat, y["test"]), "n_factors": args.n_factors, "lr": args.lr, "reg": args.reg,
        "lr_w": args.lr_w, "reg_w": model.reg_w, "lr_decay": args.lr_decay,
        "patience": args.patience, "n_extra": int(model.w.size), "epochs": logs,
    }, indent=2))
    print("wrote", args.feat_dir / "train_log.json")


if __name__ == "__main__":
    main()