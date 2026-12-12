#!/usr/bin/env python3
"""Turn the project's clustering_metrics.json reports into readable PNG charts."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_reports(root: Path) -> list[tuple[Path, dict[str, object]]]:
    reports = []
    for path in sorted(root.rglob("clustering_metrics.json")):
        if ".git" in path.parts or ".venv" in path.parts:
            continue
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            reports.append((path, data))
    return reports


def report_kind(data: dict[str, object]) -> str:
    if "algorithm" in data and "bert" in data and "bamibert" in data:
        return "hdbscan"
    if any("/k_" in key for key in data):
        return "agglomerative"
    return "kmeans"


def safe_stem(path: Path, root: Path) -> str:
    relative = path.relative_to(root).with_suffix("")
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(relative)).strip("_")


def metric_entries(data: dict[str, object]) -> list[tuple[str, dict[str, object]]]:
    return [
        (key, value)
        for key, value in data.items()
        if isinstance(value, dict) and "cluster_sizes" in value
    ]


def plot_kmeans(data: dict[str, object], path: Path) -> None:
    entries = metric_entries(data)
    if not entries:
        return
    width = max(11, 0.75 * len(entries))
    fig, axes = plt.subplots(3, 1, figsize=(width, 12), constrained_layout=True)
    labels = [key.replace("/", "\n") for key, _ in entries]

    values = [entry.get("silhouette_euclidean", np.nan) for _, entry in entries]
    axes[0].bar(np.arange(len(entries)), values, color="#4c78a8")
    axes[0].set_title("K-means: Euclidean silhouette by model and run")
    axes[0].set_ylabel("Silhouette (higher = better separation)")
    axes[0].set_xticks(np.arange(len(entries)), labels, rotation=45, ha="right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    cluster_labels = sorted({
        str(label)
        for _, entry in entries
        for label in entry.get("cluster_sizes", {})
    }, key=lambda value: int(value))
    bottom = np.zeros(len(entries))
    for cluster_label in cluster_labels:
        shares = []
        for _, entry in entries:
            sizes = entry.get("cluster_sizes", {})
            total = sum(sizes.values())
            shares.append(sizes.get(cluster_label, 0) / total if total else 0)
        axes[1].bar(np.arange(len(entries)), shares, bottom=bottom, label=f"Cluster {cluster_label}")
        bottom += shares
    axes[1].set_title("Cluster-size balance (each bar totals 100%; cluster IDs are run-specific)")
    axes[1].set_ylabel("Share of examples")
    axes[1].set_xticks(np.arange(len(entries)), labels, rotation=45, ha="right", fontsize=8)
    axes[1].legend(ncol=min(4, max(1, len(cluster_labels))), fontsize=8, loc="upper right")

    agreement = [
        (key, seed_pair, value)
        for key, value in data.items()
        if key.endswith("seed_agreement_ari") and isinstance(value, dict)
        for seed_pair, value in value.items()
    ]
    if agreement:
        agreement_labels = [f"{model}\n{pair.replace('_vs_', ' vs ')}" for model, pair, _ in agreement]
        axes[2].bar(np.arange(len(agreement)), [value for _, _, value in agreement], color="#f58518")
        axes[2].set_xticks(np.arange(len(agreement)), agreement_labels, rotation=35, ha="right", fontsize=8)
        axes[2].set_ylim(0, 1.05)
        axes[2].set_ylabel("ARI (1 = same partition)")
        axes[2].set_title("Agreement between random seeds")
    else:
        axes[2].axis("off")
        axes[2].text(0, 0.5, "This report has no seed-agreement scores.", fontsize=12)
    axes[2].grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_agglomerative(data: dict[str, object], path: Path) -> None:
    entries = [(key, value) for key, value in metric_entries(data) if "/k_" in key]
    models = sorted({key.split("/")[0] for key, _ in entries})
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), constrained_layout=True)
    for model in models:
        model_entries = sorted(
            [(int(key.rsplit("k_", 1)[1]), value) for key, value in entries if key.startswith(model + "/")],
            key=lambda item: item[0],
        )
        ks = [k for k, _ in model_entries]
        axes[0].plot(ks, [entry.get("silhouette_cosine", np.nan) for _, entry in model_entries],
                     marker="o", label=model)
        axes[1].plot(ks, [max(entry["cluster_sizes"].values()) / sum(entry["cluster_sizes"].values())
                          for _, entry in model_entries], marker="o", label=model)
        axes[2].plot(ks, [entry.get("source_cluster_association_cramers_v", np.nan)
                          for _, entry in model_entries], marker="o", label=model)
    axes[0].set_title("Agglomerative cosine: silhouette by requested cluster count")
    axes[0].set_ylabel("Cosine silhouette")
    axes[1].set_title("Largest cluster share (near 1 means highly imbalanced)")
    axes[1].set_ylabel("Share of examples")
    axes[1].set_ylim(0, 1.05)
    axes[2].set_title("Dataset-source association")
    axes[2].set_ylabel("Cramér's V (descriptive)")
    axes[2].set_xlabel("Requested cluster count (k)")
    for axis in axes:
        axis.set_xticks(sorted({int(key.rsplit("k_", 1)[1]) for key, _ in entries}))
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_hdbscan(data: dict[str, object], path: Path) -> None:
    models = [model for model in ("bert", "bamibert") if isinstance(data.get(model), dict)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    x = np.arange(len(models))
    bottoms = np.zeros(len(models))
    all_cluster_ids = sorted({
        str(label)
        for model in models
        for label in data[model].get("cluster_sizes", {})
    }, key=lambda value: int(value))
    for cluster_id in all_cluster_ids:
        shares = []
        for model in models:
            result = data[model]
            sizes = result.get("cluster_sizes", {})
            shares.append(sizes.get(cluster_id, 0) / result.get("n_examples", 1))
        axes[0].bar(x, shares, bottom=bottoms, label=f"Cluster {cluster_id}")
        bottoms += np.asarray(shares)
    noise_shares = [data[model].get("noise_proportion", 0) for model in models]
    axes[0].bar(x, noise_shares, bottom=bottoms, color="#999999", label="Noise (-1)")
    axes[0].set_xticks(x, models)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Share of all examples")
    axes[0].set_title("HDBSCAN: cluster coverage and noise")
    axes[0].legend(fontsize=8)

    silhouettes = [data[model].get("silhouette_cosine_non_noise", np.nan) for model in models]
    bars = axes[1].bar(x, silhouettes, color=["#4c78a8", "#f58518"][:len(models)])
    for bar, model in zip(bars, models):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     f"{data[model].get('n_clusters', 0)} clusters\n"
                     f"noise {data[model].get('noise_proportion', 0):.0%}",
                     ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(x, models)
    axes[1].set_ylabel("Cosine silhouette (clustered points only)")
    axes[1].set_title("Separation among points assigned to clusters")
    axes[1].grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def source_mix_entries(data: dict[str, object], kind: str) -> list[tuple[str, dict[str, object]]]:
    if kind == "hdbscan":
        return [(model, data[model]) for model in ("bert", "bamibert")
                if isinstance(data.get(model), dict) and "source_counts_by_cluster" in data[model]]
    candidates = [(key, value) for key, value in metric_entries(data)
                  if "source_counts_by_cluster" in value]
    if kind == "agglomerative":
        preferred_k = min(
            (int(key.rsplit("k_", 1)[1]) for key, _ in candidates if "/k_" in key),
            key=lambda k: abs(k - 4), default=None,
        )
        return [(key, value) for key, value in candidates
                if preferred_k is not None and key.endswith(f"k_{preferred_k}")]
    seed_17 = [(key, value) for key, value in candidates if key.endswith("seed_17")]
    if seed_17:
        return seed_17
    return [(key, value) for key, value in candidates if "consensus" in key]


def plot_source_mix(data: dict[str, object], kind: str, path: Path) -> bool:
    selected = source_mix_entries(data, kind)
    bars: list[tuple[str, int, dict[str, int]]] = []
    sources: set[str] = set()
    for run, entry in selected:
        for cluster, cluster_data in entry.get("source_counts_by_cluster", {}).items():
            counts = cluster_data.get("by_source", {})
            bars.append((f"{run.replace('/', ' ')} c{cluster}", int(cluster_data.get("total", 0)), counts))
            sources.update(counts)
    if not bars or not sources:
        return False

    labels = [label for label, _, _ in bars]
    fig_height = max(4.5, 0.35 * len(bars))
    fig, ax = plt.subplots(figsize=(11, fig_height), constrained_layout=True)
    y = np.arange(len(bars))
    left = np.zeros(len(bars))
    for source in sorted(sources):
        proportions = np.asarray([
            counts.get(source, 0) / total if total else 0 for _, total, counts in bars
        ])
        ax.barh(y, proportions, left=left, label=source)
        left += proportions
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Proportion of cluster examples")
    ax.set_title("Dataset mix in representative clusters (numbers after labels are cluster sizes in report)")
    ax.legend(loc="lower right")
    for index, (_, total, _) in enumerate(bars):
        ax.text(1.01, index, f"n={total}", va="center", fontsize=8, clip_on=False)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def selected_source_runs(data: dict[str, object], kind: str) -> list[tuple[str, dict[str, object]]]:
    if kind == "hdbscan":
        return [(model, data[model]) for model in ("bert", "bamibert")
                if isinstance(data.get(model), dict)]

    candidates = [(key, value) for key, value in metric_entries(data)
                  if "source_counts_by_cluster" in value]
    if kind == "agglomerative":
        return [(key, value) for key, value in candidates if key.endswith("k_4")]

    consensus = [(key, value) for key, value in candidates if "consensus_17_23_42" in key]
    if consensus:
        return consensus
    return [(key, value) for key, value in candidates if key.endswith("seed_17")]


def write_combined_source_composition(
    reports: list[tuple[Path, dict[str, object]]], root: Path, output_dir: Path
) -> bool:
    rows: list[dict[str, object]] = []
    for report_path, data in reports:
        kind = report_kind(data)
        report_label = safe_stem(report_path, root)
        if kind == "hdbscan":
            method_label = "HDBSCAN"
        elif kind == "agglomerative":
            method_label = "Agglomerative cosine (k=4)"
        else:
            method_label = "K-means consensus" if any(
                "consensus_17_23_42" in key for key, _ in selected_source_runs(data, kind)
            ) else "K-means seed 17"

        for run_name, run in selected_source_runs(data, kind):
            model = run_name.split("/")[0] if "/" in run_name else run_name
            for cluster_id, cluster in run.get("source_counts_by_cluster", {}).items():
                counts = cluster.get("by_source", {})
                rows.append({
                    "method": method_label,
                    "model": model,
                    "group": f"cluster {cluster_id}",
                    "n": int(cluster.get("total", sum(counts.values()))),
                    "counts": counts,
                    "report": report_label,
                })
            if kind == "hdbscan":
                noise_counts = run.get("noise_counts_by_source", {})
                rows.append({
                    "method": method_label,
                    "model": model,
                    "group": "noise",
                    "n": int(sum(noise_counts.values())),
                    "counts": noise_counts,
                    "report": report_label,
                })

    sources = sorted({source for row in rows for source in row["counts"]})
    if not rows or len(sources) < 2:
        return False

    csv_path = output_dir / "dataset_cluster_composition.csv"
    fields = ["method", "model", "group", "n"] + [
        field for source in sources for field in (f"{source}_count", f"{source}_share")
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            record: dict[str, object] = {
                "method": row["method"], "model": row["model"],
                "group": row["group"], "n": row["n"],
            }
            for source in sources:
                count = row["counts"].get(source, 0)
                record[f"{source}_count"] = count
                record[f"{source}_share"] = f"{count / row['n']:.4f}" if row["n"] else "0"
            writer.writerow(record)

    fig_height = max(6, 0.34 * len(rows))
    fig, ax = plt.subplots(figsize=(12, fig_height), constrained_layout=True)
    y = np.arange(len(rows))
    left = np.zeros(len(rows))
    colors = {"ViSoBERT": "#4c78a8", "VieBookRead": "#f58518"}
    for source in sources:
        shares = np.asarray([
            row["counts"].get(source, 0) / row["n"] if row["n"] else 0 for row in rows
        ])
        ax.barh(y, shares, left=left, label=source,
                color=colors.get(source))
        left += shares
    labels = [f"{row['method']} | {row['model']} | {row['group']}" for row in rows]
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of examples in this cluster")
    ax.set_title(
        "Cluster composition by dataset (blue = ViSoBERT; orange = VieBookRead)\n"
        "K-means consensus, agglomerative k=4, and HDBSCAN"
    )
    for index, row in enumerate(rows):
        ax.text(1.01, index, f"n={row['n']}", va="center", fontsize=8, clip_on=False)
    fig.savefig(output_dir / "dataset_cluster_composition.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def write_metric_summary(
    reports: list[tuple[Path, dict[str, object]]], root: Path, output_dir: Path
) -> Path:
    """Write silhouette and source-association metrics for every reported run."""
    rows: list[tuple[str, str, str, str, str, str]] = []
    for report_path, data in reports:
        kind = report_kind(data)
        report = str(report_path.relative_to(root))
        for run_name, entry in metric_entries(data):
            if kind == "hdbscan":
                algorithm, setting = "HDBSCAN", "cosine"
                model = run_name
                silhouette_key = "silhouette_cosine_non_noise"
                silhouette_label = "cosine (non-noise)"
            elif kind == "agglomerative":
                algorithm, setting = "Agglomerative", run_name.rsplit("/", 1)[-1]
                model = run_name.split("/", 1)[0]
                silhouette_key = "silhouette_cosine"
                silhouette_label = "cosine"
            else:
                algorithm = "K-means"
                model, setting = run_name.split("/", 1) if "/" in run_name else (run_name, "")
                silhouette_key = "silhouette_euclidean"
                silhouette_label = "euclidean"
            silhouette = entry.get(silhouette_key)
            cramers_v = entry.get("source_cluster_association_cramers_v")
            rows.append((
                report, algorithm, model, setting,
                f"{silhouette:.4f} ({silhouette_label})" if isinstance(silhouette, (int, float)) else "n/a",
                f"{cramers_v:.4f}" if isinstance(cramers_v, (int, float)) else "n/a",
            ))

    headers = ("Report", "Algorithm", "Model", "Run / k", "Silhouette", "Cramer's V")
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    lines = ["Clustering metrics summary", "Silhouette values are labeled by distance; HDBSCAN uses clustered (non-noise) points.",
             "Cramer's V measures association between cluster assignment and dataset source; n/a means unavailable.", ""]
    lines.append("  ".join(header.ljust(widths[i]) for i, header in enumerate(headers)))
    lines.append("  ".join("-" * width for width in widths))
    lines.extend("  ".join(value.ljust(widths[i]) for i, value in enumerate(row)) for row in rows)
    path = output_dir / "clustering_metrics_summary.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."),
                        help="Search this folder recursively for clustering_metrics.json files.")
    parser.add_argument("--output-dir", type=Path, default=Path("clustering_metric_charts"))
    args = parser.parse_args()

    reports = load_reports(args.root.resolve())
    if not reports:
        raise FileNotFoundError(f"No clustering_metrics.json reports found under {args.root}")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, str]] = []

    for report_path, data in reports:
        kind = report_kind(data)
        stem = safe_stem(report_path, args.root.resolve())
        chart_path = output_dir / f"{stem}_{kind}.png"
        if kind == "hdbscan":
            plot_hdbscan(data, chart_path)
        elif kind == "agglomerative":
            plot_agglomerative(data, chart_path)
        else:
            plot_kmeans(data, chart_path)
        index.append({"report": str(report_path), "chart": chart_path.name, "type": kind})

        source_path = output_dir / f"{stem}_source_mix.png"
        if plot_source_mix(data, kind, source_path):
            index[-1]["source_chart"] = source_path.name

    has_combined_source_chart = write_combined_source_composition(
        reports, args.root.resolve(), output_dir
    )
    metric_summary_path = write_metric_summary(reports, args.root.resolve(), output_dir)
    index.append({
        "report": "all clustering metrics reports",
        "table": metric_summary_path.name,
        "type": "silhouette and Cramer's V summary",
    })
    if has_combined_source_chart:
        index.append({
            "report": "combined source composition from available metric reports",
            "chart": "dataset_cluster_composition.png",
            "table": "dataset_cluster_composition.csv",
            "type": "dataset composition comparison",
        })

    with (output_dir / "chart_index.json").open("w", encoding="utf-8") as handle:
        json.dump(index, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"Created {len(index)} report chart(s) in {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
