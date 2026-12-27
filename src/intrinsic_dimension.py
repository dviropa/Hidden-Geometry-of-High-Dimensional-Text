
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "svd_300"
OUT = ROOT / "results" / "intrinsic_dimension"
OUT.mkdir(parents=True, exist_ok=True)

Z = np.load(DATA / "embedding.npy")

DIMENSIONS = [50, 100, 200, 300]
NEIGHBORS = [5, 10, 15, 20]

def levina_bickel_mle(X, k):
    model = NearestNeighbors(
        n_neighbors=k + 1,
        metric="euclidean",
        algorithm="auto",
        n_jobs=-1
    )
    model.fit(X)

    distances, _ = model.kneighbors(X)

    # Exclude the query point itself
    distances = distances[:, 1:]

    # Remove points with zero-distance neighbors
    valid = np.all(distances > 1e-12, axis=1)
    distances = distances[valid]

    if len(distances) == 0:
        return np.nan, 0

    # Standard local MLE: use k-1 inner distances
    T_k = distances[:, -1]
    log_ratios = np.log(
        T_k[:, None] / distances[:, :-1]
    )

    denominator = np.mean(log_ratios, axis=1)

    valid_estimates = denominator > 1e-12
    local_dim = 1.0 / denominator[valid_estimates]

    # Global inverse-mean estimator
    estimate = 1.0 / np.mean(
        denominator[valid_estimates]
    )

    return estimate, len(local_dim)

results = []

for d in DIMENSIONS:
    X_reduced = Z[:, :d]

    for k in NEIGHBORS:
        estimate, valid_count = levina_bickel_mle(
            X_reduced, k
        )

        results.append({
            "dimension": d,
            "k": k,
            "estimated_intrinsic_dimension": estimate,
            "valid_samples": valid_count
        })

        print(
            f"SVD={d:3d}, k={k:2d}, "
            f"MLE={estimate:.2f}, "
            f"valid={valid_count}"
        )

df = pd.DataFrame(results)
df.to_csv(OUT / "mle_results.csv", index=False)

plt.figure(figsize=(9, 5))

for d in DIMENSIONS:
    subset = df[df["dimension"] == d]

    plt.plot(
        subset["k"],
        subset["estimated_intrinsic_dimension"],
        marker="o",
        label=f"SVD {d}"
    )

plt.xlabel("Number of neighbors (k)")
plt.ylabel("Estimated intrinsic dimension")
plt.title("Levina-Bickel MLE")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "mle_comparison.png", dpi=300)
plt.close()

print("\nResults saved to:", OUT)
