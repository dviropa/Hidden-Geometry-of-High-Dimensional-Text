"""Repeat geometry comparisons across five stratified samples and random seeds.
Place in src/ next to geometry_validation.py; run: python src/geometry_stability.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import load_npz
from sklearn.model_selection import train_test_split
from sklearn.decomposition import TruncatedSVD
from sklearn.random_projection import SparseRandomProjection
from geometry_validation import pair_distances, neighbor_indices

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed'
OUT = ROOT / 'results' / 'geometry_stability'
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 123, 456, 789, 2026]
N = 2000
N_PAIRS = 20000
K = 10
DIMS = [50, 100, 200, 300]
# RP 500 included as an extra condition, not a paired comparison with SVD.
RP_DIMS = DIMS + [500]


def measure(method, dimension, Z, seed, ia, ib, baseline, baseline_neighbors):
    distances = pair_distances(Z, ia, ib)
    relative_errors = np.abs(distances / baseline - 1.0)
    projected_neighbors = neighbor_indices(Z, K)
    overlap = np.mean([
        len(set(original).intersection(projected)) / K
        for original, projected in zip(baseline_neighbors, projected_neighbors)
    ])
    return dict(seed=seed, method=method, dimensions=dimension,
                median_relative_distance_error=float(np.median(relative_errors)),
                mean_relative_distance_error=float(np.mean(relative_errors)),
                p95_relative_distance_error=float(np.quantile(relative_errors, .95)),
                fraction_within_10pct=float(np.mean(relative_errors <= .10)),
                fraction_within_20pct=float(np.mean(relative_errors <= .20)),
                distance_cv=float(np.std(distances) / np.mean(distances)),
                neighbor_overlap_at_10=float(overlap))


def main():
    X = load_npz(DATA / 'X_clean.npz').tocsr()
    y = np.load(DATA / 'y_clean.npy')
    rows = []
    for seed in SEEDS:
        print(f'\n=== Seed {seed} ===', flush=True)
        selected, _ = train_test_split(np.arange(X.shape[0]), train_size=N,
                                       stratify=y, random_state=seed)
        sample = X[selected]
        rng = np.random.default_rng(seed)
        ia = rng.integers(0, N, size=N_PAIRS)
        ib = rng.integers(0, N - 1, size=N_PAIRS)
        ib += (ib >= ia)
        baseline = pair_distances(sample, ia, ib)
        if np.any(baseline <= 0):
            raise ValueError('Zero original-space distance; verify data cleaning.')
        baseline_neighbors = neighbor_indices(sample, K)
        rows.append(dict(seed=seed, method='Original', dimensions=sample.shape[1],
                         median_relative_distance_error=0.,
                         mean_relative_distance_error=0.,
                         p95_relative_distance_error=0.,
                         fraction_within_10pct=1., fraction_within_20pct=1.,
                         distance_cv=float(np.std(baseline) / np.mean(baseline)),
                         neighbor_overlap_at_10=1.))

        print('  SVD 300...', flush=True)
        svd = TruncatedSVD(n_components=300, algorithm='randomized', n_iter=7,
                           random_state=seed)
        embedding = svd.fit_transform(sample)
        for dimension in DIMS:
            result = measure('SVD', dimension, embedding[:, :dimension], seed,
                             ia, ib, baseline, baseline_neighbors)
            rows.append(result)
            print(f"  SVD {dimension:3d}: error={result['median_relative_distance_error']:.4f}, "
                  f"overlap={result['neighbor_overlap_at_10']:.4f}", flush=True)

        for dimension in RP_DIMS:
            projection = SparseRandomProjection(n_components=dimension, density='auto',
                                                dense_output=True, random_state=seed)
            embedding = np.asarray(projection.fit_transform(sample))
            result = measure('RP', dimension, embedding, seed,
                             ia, ib, baseline, baseline_neighbors)
            rows.append(result)
            print(f"  RP  {dimension:3d}: error={result['median_relative_distance_error']:.4f}, "
                  f"overlap={result['neighbor_overlap_at_10']:.4f}", flush=True)

        # Incremental save, so partial results survive an interrupted run.
        pd.DataFrame(rows).to_csv(OUT / 'stability_runs.csv', index=False)

    df = pd.DataFrame(rows)
    metrics = ['median_relative_distance_error', 'mean_relative_distance_error',
               'p95_relative_distance_error', 'fraction_within_10pct',
               'fraction_within_20pct', 'distance_cv', 'neighbor_overlap_at_10']
    summary = df.groupby(['method', 'dimensions'])[metrics].agg(['mean', 'std'])
    summary.columns = ['_'.join(pair) for pair in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(OUT / 'stability_summary.csv', index=False)

    for metric, filename, ylabel in [
        ('median_relative_distance_error', 'stability_distance_error.png',
         'Median relative distance error'),
        ('neighbor_overlap_at_10', 'stability_neighbor_overlap.png',
         'Neighbor overlap@10'),
        ('distance_cv', 'stability_distance_cv.png',
         'Distance coefficient of variation')
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in ['SVD', 'RP']:
            part = summary[summary['method'] == method].sort_values('dimensions')
            ax.errorbar(part['dimensions'], part[f'{metric}_mean'],
                        yerr=part[f'{metric}_std'], marker='o', capsize=3,
                        label=method)
        if metric == 'distance_cv':
            base = summary.loc[summary.method == 'Original', f'{metric}_mean'].iloc[0]
            ax.axhline(base, linestyle='--', color='gray', label='Original mean')
        ax.set(xlabel='Target dimensions', ylabel=ylabel)
        ax.grid(alpha=.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=250)
        plt.close(fig)

    print('\n=== SUMMARY (mean ± sample std across five seeds) ===', flush=True)
    display_cols = ['method', 'dimensions',
                    'median_relative_distance_error_mean',
                    'median_relative_distance_error_std',
                    'neighbor_overlap_at_10_mean',
                    'neighbor_overlap_at_10_std',
                    'distance_cv_mean', 'distance_cv_std']
    print(summary[display_cols].round(4).to_string(index=False))
    print('\nSaved to:', OUT)


if __name__ == '__main__':
    main()
