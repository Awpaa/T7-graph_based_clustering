"""
Make graphs from a single results CSV.

Usage:
    python plot_results.py path/to/results.csv
    python plot_results.py path/to/results.csv --show      # also open the window

The PNG files are saved in the same folder as the CSV.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

METRICS = {
    "ari": "ARI",
    "nmi": "NMI",
    "graph_build_time_seconds": "Graph build time (s)",
    "clustering_time_seconds": "Clustering time (s)",
    "memory_usage_graph_mb": "Graph memory (MB)",
    "memory_usage_clustering_mb": "Clustering memory (MB)",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", help="path to a results.csv file")
    parser.add_argument("--show", action="store_true", help="open the plot window")
    args = parser.parse_args()

    csv_path = Path(args.csv_path).expanduser().resolve()
    if not csv_path.is_file():
        sys.exit(f"File not found: {csv_path}")

    df = pd.read_csv(csv_path)

    missing = [c for c in ["n_points", *METRICS] if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns in CSV: {missing}\nFound: {list(df.columns)}")

    # One line per graph_type / n_neighbors combination (if those columns exist)
    group_cols = [c for c in ["graph_type", "n_neighbors"] if c in df.columns]
    title = csv_path.parent.name or csv_path.stem
    if "algorithm" in df.columns:
        title = ", ".join(df["algorithm"].astype(str).unique())

    def label_for(key):
        key = key if isinstance(key, tuple) else (key,)
        parts = []
        for col, val in zip(group_cols, key):
            parts.append(f"k={val}" if col == "n_neighbors" else str(val))
        return " | ".join(parts)

    # ---- One figure with all 6 metrics ----
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (col, name) in zip(axes.flat, METRICS.items()):
        if group_cols:
            for key, g in df.groupby(group_cols):
                g = g.sort_values("n_points")
                ax.plot(g["n_points"], g[col], marker="o", label=label_for(key))
        else:
            g = df.sort_values("n_points")
            ax.plot(g["n_points"], g[col], marker="o")
        ax.set_title(name)
        ax.set_xlabel("Number of points")
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.3)
    if group_cols:
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4)
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])

    out_all = csv_path.with_name(f"{csv_path.stem}_all_metrics.png")
    fig.savefig(out_all, dpi=150)
    print("Saved", out_all)

    # ---- One separate PNG per metric ----
    for col, name in METRICS.items():
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        if group_cols:
            for key, g in df.groupby(group_cols):
                g = g.sort_values("n_points")
                ax2.plot(g["n_points"], g[col], marker="o", label=label_for(key))
            ax2.legend()
        else:
            g = df.sort_values("n_points")
            ax2.plot(g["n_points"], g[col], marker="o")
        ax2.set_title(f"{title}: {name}")
        ax2.set_xlabel("Number of points")
        ax2.set_ylabel(name)
        ax2.grid(True, alpha=0.3)
        fig2.tight_layout()
        out = csv_path.with_name(f"{csv_path.stem}_{col}.png")
        fig2.savefig(out, dpi=150)
        print("Saved", out)
        plt.close(fig2)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()