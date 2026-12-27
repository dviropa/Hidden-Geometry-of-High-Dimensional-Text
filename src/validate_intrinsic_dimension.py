
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "intrinsic_validation"
OUT.mkdir(parents=True, exist_ok=True)

N_SAMPLES = 2000
SEEDS = [42, 123, 456, 789, 2026]
DIMENSIONS = [50, 100, 200, 300]
K_VALUES = [5, 10, 15, 20]


def mle_from_distances(distances, k):
    """
    Levina-Bickel global inverse-mean estimator.

    distances: sorted distances to neighbors,
               excluding the query point itself.
    """
    d = distances[:, :k]

    valid = np.all(np.isfinite(d), axis=1)
    valid &= np.all(d > 1e-12, axis=1)

    d = d[valid]

    if len(d) == 0:
        return np.nan, 0

    T_k = d[:, -1]

    logs = np.log(
        T_k[:, None] / d[:, :-1]
    )

    local_denominator = logs.mean(axis=1)

    valid_local = (
        np.isfinite(local_denominator)
        & (local_denominator > 1e-12)
    )

    local_denominator = local_denominator[valid_local]

    if len(local_denominator) == 0:
        return np.nan, 0

    estimate = 1.0 / local_denominator.mean()

    return float(estimate), len(local_denominator)


def estimate_all_k(X, k_values):
    """
    Compute neighbors once and reuse the distances.
    """
    max_k = max(k_values)

    model = NearestNeighbors(
        n_neighbors=max_k + 1,
        metric="euclidean",
        n_jobs=-1
    )
    model.fit(X)

    # Query includes each point itself.
    distances, indices = model.kneighbors(X)

    # Remove self by index rather than assuming
    # it always occupies the first position.
    clean_distances = np.empty(
        (X.shape[0], max_k),
        dtype=float
    )

    for i in range(X.shape[0]):
        row = distances[i, indices[i] != i]

        if len(row) < max_k:
            raise RuntimeError(
                "Insufficient non-self neighbors"
            )

        clean_distances[i] = row[:max_k]

    results = {}

    for k in k_values:
        results[k] = mle_from_distances(
            clean_distances, k
        )

    return results


# =====================================
# EXPERIMENT 1: SYNTHETIC CALIBRATION
# =====================================

print("\n=== EXPERIMENT 1: CALIBRATION ===", flush=True)

calibration_rows = []

for true_dim in [5, 10, 20, 30]:
    for seed in SEEDS:
        rng = np.random.default_rng(seed)

        X_synthetic = rng.normal(
            size=(N_SAMPLES, true_dim)
        )

        estimates = estimate_all_k(
            X_synthetic, K_VALUES
        )

        for k, (estimated, valid) in estimates.items():
            calibration_rows.append({
                "true_dimension": true_dim,
                "seed": seed,
                "k": k,
                "estimated_dimension": estimated,
                "absolute_error": abs(
                    estimated - true_dim
                ),
                "relative_error": (
                    abs(estimated - true_dim)
                    / true_dim
                ),
                "valid_samples": valid
            })

            print(
                f"true={true_dim:2d}, "
                f"seed={seed:4d}, "
                f"k={k:2d}, "
                f"MLE={estimated:.2f}",
                flush=True
            )

calibration = pd.DataFrame(calibration_rows)

calibration.to_csv(
    OUT / "calibration_results.csv",
    index=False
)

calibration_summary = (
    calibration
    .groupby(["true_dimension", "k"])
    .agg(
        mean_estimate=("estimated_dimension", "mean"),
        std_estimate=("estimated_dimension", "std"),
        mean_relative_error=("relative_error", "mean")
    )
    .reset_index()
)

calibration_summary.to_csv(
    OUT / "calibration_summary.csv",
    index=False
)

plt.figure(figsize=(9, 5))

for k in K_VALUES:
    subset = calibration_summary[
        calibration_summary["k"] == k
    ]

    plt.errorbar(
        subset["true_dimension"],
        subset["mean_estimate"],
        yerr=subset["std_estimate"],
        marker="o",
        capsize=3,
        label=f"k={k}"
    )

plt.plot(
    [5, 30],
    [5, 30],
    "k--",
    label="Ideal estimate"
)

plt.xlabel("True intrinsic dimension")
plt.ylabel("Estimated intrinsic dimension")
plt.title("MLE Calibration on Gaussian Data")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUT / "calibration.png",
    dpi=300
)
plt.close()


# =====================================
# EXPERIMENT 2: SAMPLE STABILITY
# =====================================

print("\n=== EXPERIMENT 2: STABILITY ===", flush=True)

X = load_npz(DATA / "X_clean.npz").tocsr()
y = np.load(DATA / "y_clean.npy")

stability_rows = []

for seed in SEEDS:
    print(f"\nSeed: {seed}", flush=True)

    indices, _ = train_test_split(
        np.arange(X.shape[0]),
        train_size=N_SAMPLES,
        stratify=y,
        random_state=seed
    )

    X_sample = X[indices]

    svd = TruncatedSVD(
        n_components=300,
        algorithm="randomized",
        n_iter=7,
        random_state=seed
    )

    print("Running SVD...", flush=True)
    Z = svd.fit_transform(X_sample)

    for d in DIMENSIONS:
        estimates = estimate_all_k(
            Z[:, :d], K_VALUES
        )

        for k, (estimated, valid) in estimates.items():
            stability_rows.append({
                "seed": seed,
                "svd_components": d,
                "k": k,
                "estimated_dimension": estimated,
                "valid_samples": valid
            })

            print(
                f"SVD={d:3d}, "
                f"k={k:2d}, "
                f"MLE={estimated:.2f}",
                flush=True
            )

    # Save progress after each seed
    pd.DataFrame(stability_rows).to_csv(
        OUT / "stability_results.csv",
        index=False
    )

stability = pd.DataFrame(stability_rows)

stability_summary = (
    stability
    .groupby(["svd_components", "k"])
    .agg(
        mean_estimate=("estimated_dimension", "mean"),
        std_estimate=("estimated_dimension", "std"),
        min_estimate=("estimated_dimension", "min"),
        max_estimate=("estimated_dimension", "max")
    )
    .reset_index()
)

stability_summary.to_csv(
    OUT / "stability_summary.csv",
    index=False
)

plt.figure(figsize=(9, 5))

for d in DIMENSIONS:
    subset = stability_summary[
        stability_summary["svd_components"] == d
    ]

    plt.errorbar(
        subset["k"],
        subset["mean_estimate"],
        yerr=subset["std_estimate"],
        marker="o",
        capsize=3,
        label=f"SVD {d}"
    )

plt.xlabel("Number of neighbors (k)")
plt.ylabel("Estimated intrinsic dimension")
plt.title("MLE Stability Across Random Samples")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    OUT / "stability.png",
    dpi=300
)
plt.close()

print("\n=== CALIBRATION SUMMARY ===")
print(calibration_summary.to_string(index=False))

print("\n=== STABILITY SUMMARY ===")
print(stability_summary.to_string(index=False))

print("\nAll results saved to:", OUT)
