"""Compares optimizers at 2 to 18 qubits (steps of 2), 5 layers, 5 epochs.
Keep next to quantum_heart.py and experiments.py.

  python big_experiment.py data.csv --qubits 2 4 6      smaller, faster run
  python big_experiment.py data.csv                    all of 2 to 18 (hours)

Circuit simulation is slow row by row, so this uses a SAMPLE of the rows.
Finished runs are saved in big_results.xlsx and skipped if you run it again.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.model_selection import train_test_split

from experiments import OPTIMIZERS, prepare
from quantum_heart import SEED, best_threshold, metrics, read_table

OUT = "big_results.xlsx"
BATCH = 32


def sample(idx, y, n):
    if n >= len(idx):
        return idx
    return train_test_split(idx, train_size=n, stratify=y[idx], random_state=SEED)[0]


def run(data, n, layers, optimizer, epochs):
    X, y, tr, va, te = data
    wires = range(n)

    @qml.qnode(qml.device("lightning.qubit", wires=n), interface="autograd",
               diff_method="adjoint", device_vjp=True)
    def circuit(weights, x):
        for layer in range(layers):
            qml.AngleEmbedding(x, wires=wires, rotation="Y")
            qml.StronglyEntanglingLayers(weights[layer:layer + 1], wires=wires)
        return [qml.expval(qml.PauliZ(i)) for i in wires]

    r = np.random.default_rng(SEED)
    params = [pnp.array(r.normal(0, .3, (layers, n, 3)), requires_grad=True),
              pnp.array(r.normal(0, 1, n), requires_grad=True),
              pnp.array(0.0, requires_grad=True)]

    def forward(weights, w, b, row):
        z = pnp.stack(circuit(weights, pnp.array(X[row], requires_grad=False)))
        return 1 / (1 + pnp.exp(-(pnp.dot(z, w) + b)))

    def loss(weights, w, b, rows):
        total = 0
        for row in rows:
            p = pnp.clip(forward(weights, w, b, row), 1e-7, 1 - 1e-7)
            total = total - (y[row] * pnp.log(p) + (1 - y[row]) * pnp.log(1 - p))
        return total / len(rows)

    opt = OPTIMIZERS[optimizer](0.02 if optimizer == "rmsprop" else 0.05)
    start = time.time()
    for epoch in range(epochs):
        order = r.permutation(tr)
        costs = []
        for i in range(0, len(order), BATCH):
            rows = order[i:i + BATCH]
            grad_fn = lambda a, b, c: loss(a, b, c, rows)
            params, cost = opt.step_and_cost(grad_fn, *params)
            costs.append(float(cost))
            print(f"\r  epoch {epoch + 1}/{epochs}  batch {len(costs)}", end="", flush=True)
        print(f"  loss {np.mean(costs):.4f}  ({time.time() - start:.0f} s so far)", flush=True)

    p_va = np.array([float(forward(*params, i)) for i in va])
    p_te = np.array([float(forward(*params, i)) for i in te])
    t = best_threshold(y[va], p_va)
    val, test = metrics(y[va], p_va, t), metrics(y[te], p_te, t)
    return {"qubits": n, "layers": layers, "epochs": epochs, "optimizer": optimizer,
            "train rows": len(tr), "val balanced accuracy": val["Balanced accuracy"],
            **{"test " + k: v for k, v in test.items()},
            "seconds": round(time.time() - start)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--qubits", type=int, nargs="+", default=list(range(2, 19, 2)))
    ap.add_argument("--optimizers", nargs="+", choices=list(OPTIMIZERS), default=list(OPTIMIZERS))
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--rows", type=int, default=300, help="training rows to sample")
    a = ap.parse_args()

    df = read_table(a.input)
    results = pd.read_excel(OUT).to_dict("records") if os.path.exists(OUT) else []
    done = {(r["qubits"], r["layers"], r["optimizer"], r["epochs"], r["train rows"]) for r in results}

    for n in a.qubits:
        X, y, tr, va, te = prepare(df, n)
        data = (X, y, sample(tr, y, a.rows), sample(va, y, 200), sample(te, y, 500))
        for name in a.optimizers:
            if (n, a.layers, name, a.epochs, len(data[2])) in done:
                print(f"{n} qubits, {name}: already done, skipping")
                continue
            print(f"{n} qubits, {name}", flush=True)
            results.append(run(data, n, a.layers, name, a.epochs))
            pd.DataFrame(results).to_excel(OUT, index=False)
            print(f"  test balanced accuracy {results[-1]['test Balanced accuracy']:.3f}  (saved)")
    print(f"Finished. Results are in {OUT}")


if __name__ == "__main__":
    main()
