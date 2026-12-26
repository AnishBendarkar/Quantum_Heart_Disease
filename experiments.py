"""Try different components of the quantum model. Keep next to quantum_heart.py.

  python experiments.py data.csv                       one run with default settings
  python experiments.py data.csv --optimizer nesterov  change one component
  python experiments.py data.csv --compare             run all comparisons

Results are saved to experiments.xlsx (replaced on each run).
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from quantum_heart import SEED, TARGET, best_threshold, metrics, read_table

ENCODINGS = ["ry", "rx", "iqp"]
CIRCUITS = ["strong", "basic", "twodesign"]
OPTIMIZERS = {"adam": qml.AdamOptimizer, "nesterov": qml.NesterovMomentumOptimizer,
              "rmsprop": qml.RMSPropOptimizer}
DEFAULT = {"encoding": "ry", "circuit": "strong", "optimizer": "adam",
           "layers": 3, "qubits": 6}


def prepare(df, qubits):
    """Same preprocessing and data split as quantum_heart.py."""
    df = df[df[TARGET].notna()].reset_index(drop=True)
    y = df[TARGET].to_numpy().astype(int)
    if not df[TARGET].isin([0, 1]).all() or np.bincount(y, minlength=2).min() < 20:
        sys.exit(f"'{TARGET}' needs only 0/1 values, with at least 20 rows of each.")
    tr, te = train_test_split(np.arange(len(df)), test_size=.2, stratify=y, random_state=SEED)
    tr, va = train_test_split(tr, test_size=.15, stratify=y[tr], random_state=SEED)
    X = pd.get_dummies(df.drop(columns=[TARGET]), dtype=float)
    if X.shape[1] < qubits - 1:
        sys.exit("Too few input columns for this many qubits. Lower --qubits.")
    Z = SimpleImputer(strategy="median", keep_empty_features=True).fit(X.iloc[tr]).transform(X)
    Z = StandardScaler().fit(Z[tr]).transform(Z)
    guide = LogisticRegression(max_iter=3000).fit(Z[tr], y[tr])
    Q = np.column_stack([guide.decision_function(Z),
                         PCA(qubits - 1, random_state=SEED).fit(Z[tr]).transform(Z)])
    Q = StandardScaler().fit(Q[tr]).transform(Q)
    return np.clip(Q, -3, 3) * (np.pi / 3), y, tr, va, te


def build(cfg):
    n, wires = cfg["qubits"], range(cfg["qubits"])
    size = {"strong": (n, 3), "basic": (n,), "twodesign": (3 * n - 2,)}[cfg["circuit"]]

    @qml.qnode(qml.device("default.qubit", wires=n), interface="autograd",
               diff_method="backprop")
    def circuit(weights, x):
        for layer in range(cfg["layers"]):
            if cfg["encoding"] == "iqp":
                qml.IQPEmbedding(x, wires=wires)
            else:
                qml.AngleEmbedding(x, wires=wires, rotation=cfg["encoding"][1].upper())
            w = weights[layer]
            if cfg["circuit"] == "strong":
                qml.StronglyEntanglingLayers(w[None], wires=wires)
            elif cfg["circuit"] == "basic":
                qml.BasicEntanglerLayers(w[None], wires=wires)
            else:
                qml.SimplifiedTwoDesign(w[:n], w[n:].reshape((1, n - 1, 2)), wires=wires)
        return [qml.expval(qml.PauliZ(i)) for i in wires]

    return circuit, (cfg["layers"], *size)


def run(df, cfg, epochs):
    start = time.time()
    X, y, tr, va, te = prepare(df, cfg["qubits"])
    circuit, shape = build(cfg)
    r = np.random.default_rng(SEED)
    params = [pnp.array(r.normal(0, .3, shape), requires_grad=True),
              pnp.array(r.normal(0, 1, cfg["qubits"]), requires_grad=True),
              pnp.array(0.0, requires_grad=True)]

    def forward(weights, w, b, xb):
        z = pnp.stack(circuit(weights, xb), axis=1)
        return 1 / (1 + pnp.exp(-(pnp.dot(z, w) + b)))

    def loss(weights, w, b, xb, yb):
        p = pnp.clip(forward(weights, w, b, xb), 1e-7, 1 - 1e-7)
        return -pnp.mean(yb * pnp.log(p) + (1 - yb) * pnp.log(1 - p))

    # RMSProp and Nesterov use a smaller or equal step so training stays stable
    opt = OPTIMIZERS[cfg["optimizer"]](0.02 if cfg["optimizer"] == "rmsprop" else 0.05)
    for _ in range(epochs):
        order = r.permutation(tr)
        for i in range(0, len(order), 128):
            idx = order[i:i + 128]
            out = opt.step(loss, *params,
                           pnp.array(X[idx], requires_grad=False),
                           pnp.array(y[idx], requires_grad=False))
            params = list(out[:3])

    p = np.concatenate([np.asarray(forward(*params, X[i:i + 1000]))
                        for i in range(0, len(X), 1000)])
    t = best_threshold(y[va], p[va])
    val, test = metrics(y[va], p[va], t), metrics(y[te], p[te], t)
    return {**cfg, "epochs": epochs,
            "val balanced accuracy": val["Balanced accuracy"], "val ROC AUC": val["ROC AUC"],
            **{"test " + k: v for k, v in test.items()},
            "seconds": round(time.time() - start)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--encoding", choices=ENCODINGS, default="ry")
    ap.add_argument("--circuit", choices=CIRCUITS, default="strong")
    ap.add_argument("--optimizer", choices=list(OPTIMIZERS), default="adam")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--qubits", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--features", help="use only these columns, e.g. age,bmi,cholesterol")
    ap.add_argument("--compare", action="store_true",
                    help="change one component at a time from the default")
    a = ap.parse_args()

    df = read_table(a.input)
    if TARGET not in df.columns:
        sys.exit(f"Column '{TARGET}' is required.")
    if a.features:
        names = [c.strip().lower() for c in a.features.split(",")]
        missing = [c for c in names if c not in df.columns or c == TARGET]
        if missing:
            sys.exit(f"Cannot use {missing}. Available: {[c for c in df.columns if c != TARGET]}")
        df = df[names + [TARGET]]

    if a.compare:
        changes = ([{}] + [{"encoding": e} for e in ["rx", "iqp"]]
                   + [{"circuit": c} for c in ["basic", "twodesign"]]
                   + [{"optimizer": o} for o in ["nesterov", "rmsprop"]]
                   + [{"layers": n} for n in [1, 5]] + [{"qubits": n} for n in [4, 8]])
        configs = [{**DEFAULT, **c} for c in changes]
    else:
        configs = [{k: getattr(a, k) for k in DEFAULT}]

    rows = []
    for i, cfg in enumerate(configs, 1):
        print(f"[{i}/{len(configs)}] {cfg}", flush=True)
        row = run(df, cfg, a.epochs)
        row["inputs"] = a.features or "all columns"
        rows.append(row)
        print(f"    validation balanced accuracy {row['val balanced accuracy']:.3f}, "
              f"test {row['test Balanced accuracy']:.3f}, {row['seconds']} s")
        table = pd.DataFrame(rows).sort_values("val balanced accuracy", ascending=False)
        table.to_excel("experiments.xlsx", index=False)  # saved after every run
    print("Saved experiments.xlsx (best validation result first)")


if __name__ == "__main__":
    main()
