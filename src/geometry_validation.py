"""Distance preservation, concentration and neighbor overlap on 20 Newsgroups.
Run from any directory: python path/to/geometry_validation.py
Requires numpy, scipy, pandas, matplotlib, scikit-learn.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import load_npz
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.random_projection import SparseRandomProjection

ROOT = Path(__file__).resolve().parents[1] if Path(__file__).resolve().parent.name == 'src' else Path.cwd()
DATA = ROOT / 'data' / 'processed'
OUT = ROOT / 'results' / 'geometry_validation'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
N = 2000
N_PAIRS = 20000
K_NEIGHBORS = 10
DIMS = [50, 100, 200, 300, 500]


def neighbor_indices(A, k):
    nn = NearestNeighbors(n_neighbors=k+1, algorithm='brute', metric='euclidean', n_jobs=-1)
    nn.fit(A)
    _, idx = nn.kneighbors(A)
    # Exclude the query point by index, not by assuming it is in column zero.
    return np.stack([row[row != i][:k] for i, row in enumerate(idx)])


def pair_distances(A, ia, ib):
    if hasattr(A, 'tocsr'):
        norms = np.asarray(A.multiply(A).sum(axis=1)).ravel()
        dots = np.asarray(A[ia].multiply(A[ib]).sum(axis=1)).ravel()
        sq = norms[ia] + norms[ib] - 2 * dots
    else:
        sq = np.sum((A[ia] - A[ib]) ** 2, axis=1)
    return np.sqrt(np.maximum(sq, 0))


def main():
    X = load_npz(DATA / 'X_clean.npz').tocsr()
    y = np.load(DATA / 'y_clean.npy')
    selected, _ = train_test_split(np.arange(X.shape[0]), train_size=N,
                                   stratify=y, random_state=SEED)
    X = X[selected]
    rng = np.random.default_rng(SEED)
    ia = rng.integers(0, N, size=N_PAIRS)
    ib = rng.integers(0, N - 1, size=N_PAIRS)
    ib += (ib >= ia)  # guaranteed distinct pairs

    print('Computing original-space distances and neighbors...', flush=True)
    base_dist = pair_distances(X, ia, ib)
    base_neighbors = neighbor_indices(X, K_NEIGHBORS)
    if np.any(base_dist <= 0):
        raise ValueError('Zero distance between distinct samples; check cleaning.')

    records = []
    def evaluate(method, d, Z):
        dist = pair_distances(Z, ia, ib)
        rel_error = np.abs(dist / base_dist - 1)
        projected_neighbors = neighbor_indices(Z, K_NEIGHBORS)
        overlap = np.mean([
            len(set(a).intersection(b)) / K_NEIGHBORS
            for a, b in zip(base_neighbors, projected_neighbors)
        ])
        records.append(dict(method=method, dimensions=d,
                            mean_relative_distance_error=float(np.mean(rel_error)),
                            median_relative_distance_error=float(np.median(rel_error)),
                            p95_relative_distance_error=float(np.quantile(rel_error, .95)),
                            fraction_within_10pct=float(np.mean(rel_error <= .10)),
                            fraction_within_20pct=float(np.mean(rel_error <= .20)),
                            distance_mean=float(np.mean(dist)),
                            distance_cv=float(np.std(dist) / np.mean(dist)),
                            neighbor_overlap_at_10=float(overlap)))
        print(f'{method:>7} d={d:3d} | median err={np.median(rel_error):.3f} '
              f'| p95={np.quantile(rel_error,.95):.3f} '
              f'| overlap@10={overlap:.3f}', flush=True)

    records.append(dict(method='Original', dimensions=X.shape[1],
                        mean_relative_distance_error=0.,
                        median_relative_distance_error=0.,
                        p95_relative_distance_error=0.,
                        fraction_within_10pct=1., fraction_within_20pct=1.,
                        distance_mean=float(np.mean(base_dist)),
                        distance_cv=float(np.std(base_dist) / np.mean(base_dist)),
                        neighbor_overlap_at_10=1.))

    print('Fitting TruncatedSVD (300 components)...', flush=True)
    svd = TruncatedSVD(n_components=300, algorithm='randomized', n_iter=7, random_state=SEED)
    Z_svd = svd.fit_transform(X)
    for d in [50, 100, 200, 300]:
        evaluate('SVD', d, Z_svd[:, :d])

    for d in DIMS:
        print(f'Fitting sparse random projection d={d}...', flush=True)
        rp = SparseRandomProjection(n_components=d, density='auto',
                                    dense_output=True, random_state=SEED)
        Z_rp = np.asarray(rp.fit_transform(X))
        evaluate('RP', d, Z_rp)

    df = pd.DataFrame(records)
    df.to_csv(OUT / 'geometry_results.csv', index=False)
    for col, filename, ylabel in [
        ('median_relative_distance_error', 'distance_error.png', 'Median relative distance error'),
        ('neighbor_overlap_at_10', 'neighbor_overlap.png', 'Mean neighbor overlap@10'),
        ('distance_cv', 'distance_concentration.png', 'Coefficient of variation of distances'),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in ['RP', 'SVD']:
            s = df[df.method == method].sort_values('dimensions')
            ax.plot(s.dimensions, s[col], marker='o', label=method)
        if col == 'distance_cv':
            ax.axhline(df.loc[df.method == 'Original', col].iloc[0],
                       linestyle='--', label='Original')
        ax.set(xlabel='Target dimensions', ylabel=ylabel)
        ax.legend()
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=250)
        plt.close(fig)
    print('\nRESULTS:\n', df.round(4).to_string(index=False))
    print('\nSaved to:', OUT)

if __name__ == '__main__':
    main()
