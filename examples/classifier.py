"""Run with ``uv run python examples/classifier.py [--retrain] [--model PATH]``."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from strawdome.classification.classifier import (
    KINDS,
    N_FEATURES,
    WINDOWS,
    load_model,
    make_dataset,
    save_model,
    train,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("models/classifier.joblib"))
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    model = None if args.retrain or not args.model.exists() else load_model(args.model)
    if model is not None and model.n_features_in_ != N_FEATURES:
        model = None
    if model is None:
        model = train(*make_dataset(100, np.random.default_rng(5)))
        save_model(model, args.model)
        print(f"trained and saved {args.model}")
    else:
        print(f"loaded {args.model}")

    features, labels = make_dataset(50, np.random.default_rng(6))
    predicted = model.predict(features)
    windows = features[:, 4]

    print(f"{'window [s]':>10} {'accuracy':>9} {'samples':>8}")
    for window in WINDOWS:
        mask = np.isclose(windows, window)
        print(f"{window:10.0f} {np.mean(predicted[mask] == labels[mask]):9.2f} {mask.sum():8d}")

    for window in (1.0, 3.0, 5.0, 10.0, 15.0, 20.0):
        mask = np.isclose(windows, window)
        print(f"\nconfusion matrix after {window:.0f} s (rows = true, columns = predicted)")
        matrix = confusion_matrix(labels[mask], predicted[mask], labels=KINDS)
        print(" " * 15 + "".join(f"{k[:12]:>13}" for k in KINDS))
        for kind, row in zip(KINDS, matrix, strict=True):
            print(f"{kind:>15}" + "".join(f"{v:13d}" for v in row))


if __name__ == "__main__":
    main()
