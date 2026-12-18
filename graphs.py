"""
Make graphs from results CSV files.

Usage:
    python3 plot_results.py results/KNN/Hierichal/results.csv   # one CSV
    python3 plot_results.py results                             # every results.csv below a folder
    python3 plot_results.py results --show                      # also open the plot windows

Graph type and algorithm are taken from the folder names, e.g.
    results/KNN/Hierichal/results.csv  ->  KNN_Hierichal_ari.png, ...
Folders named "Density" are skipped.
The PNG files are saved in the same folder as each CSV.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# column name -> (nice title, short name used in the file name)
METRICS = {
    "ari": ("ARI", "ari"),
    "nmi": ("NMI", "nmi"),
    "graph_build_time_seconds": ("Graph build time (s)", "graph_build_time"),
    "clustering_time_seconds": ("Clustering time (s)", "clustering_time"),
    "memory_usage_graph_mb": ("Graph memory (MB)", "graph_memory"),
    "memory_usage_clustering_mb": ("Clustering memory (MB)", "clustering_memory"),
}

SKIP_FOLDERS = {"density"}

# Fix misspelled folder names in the graph titles and file names (lowercase key)
NAME_FIXES = {
    "hierichal": "Hierarchical",
    "hierichail": "Hierarchical",
}


def method_name(csv_path, df):
    """Return (graph_type, algorithm), e.g. ("KNN", "Hierichal")."""
    algorithm = csv_path.parent.name
    graph_type = csv_path.parent.parent.name
    # Fall back to the CSV columns if the folder names look wrong
    if graph_type.lower() in ("results", ""):
        graph_type = str(df["graph_type"].iloc[0]).upper() if "graph_type" in df.columns else "unknown"
    algorithm = NAME_FIXES.get(algorithm.lower(), algorithm)
    return graph_type, algorithm


def plot_csv(csv_path, show=False):
    df = pd.read_csv(csv_path)

    missing = [c for c in ["n_points", *METRICS] if c not in df.columns]
    if missing:
        print(f"Skipping {csv_path}: missing columns {missing}")
        return

    graph_type, algorithm = method_name(csv_path, df)
    prefix = f"{graph_type}_{algorithm}"
    title = f"{graph_type} - {algorithm}"

    # One line per n_neighbors value
    group_col = "n_neighbors" if "n_neighbors" in df.columns else None

    def draw(ax, col, name):
        if group_col:
            for k, g in df.groupby(group_col):
                g = g.sort_values("n_points")
                ax.plot(g["n_points"], g[col], marker="o", label=f"k={k}")
        else:
            g = df.sort_values("n_points")
            ax.plot(g["n_points"], g[col], marker="o")
        ax.set_title(name)
        ax.set_xlabel("Number of points")
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.3)

    # ---- One figure with all 6 metrics ----
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (col, (name, _)) in zip(axes.flat, METRICS.items()):
        draw(ax, col, name)
    if group_col:
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels))
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    out_all = csv_path.with_name(f"{prefix}_all_metrics.png")
    fig.savefig(out_all, dpi=150)
    print("Saved", out_all)

    # ---- One PNG per metric ----
    for col, (name, short) in METRICS.items():
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        draw(ax2, col, f"{title}: {name}")
        ax2.set_ylabel(name)
        if group_col:
            ax2.legend()
        fig2.tight_layout()
        out = csv_path.with_name(f"{prefix}_{short}.png")
        fig2.savefig(out, dpi=150)
        print("Saved", out)
        if not show:
            plt.close(fig2)

    if show:
        plt.show()
    plt.close("all")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="a results.csv file, or a folder containing them")
    parser.add_argument("--show", action="store_true", help="open the plot windows")
    args = parser.parse_args()

    path = Path(args.path).expanduser().resolve()
    if path.is_file():
        csv_files = [path]
    elif path.is_dir():
        csv_files = sorted(path.rglob("results.csv"))
    else:
        sys.exit(f"Not found: {path}")

    csv_files = [f for f in csv_files if not any(p.lower() in SKIP_FOLDERS for p in f.parts)]
    if not csv_files:
        sys.exit(f"No results.csv files found in {path}")

    for f in csv_files:
        print(f"\n== {f}")
        plot_csv(f, show=args.show)


if __name__ == "__main__":
    main()