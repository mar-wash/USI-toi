#!/usr/bin/env python3
"""Cluster saved “tôi” embeddings with HDBSCAN and cosine distance."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from cluster_saved_embeddings import source_category, source_cluster_metrics


MODELS = ("bert", "bamibert")


def load_model(base_dir: Path, model: str) -> tuple[np.ndarray, list[dict[str, str]]]:
    stem = f"{model}_toi_"
    input_dir = next(
        (
            candidate
            for candidate in (
                base_dir,
                base_dir / "seed_17",
                base_dir / "consensus_17_23_42",
            )
            if (candidate / f"{stem}embeddings.npz").is_file()
            and (candidate / f"{stem}occurrences.csv").is_file()
        ),
        None,
    )
    if input_dir is None:
        raise FileNotFoundError(
            f"Could not find matching {model} embeddings and occurrence CSV in {base_dir}, "
            "seed_17, or consensus_17_23_42. Run the embedding script first, or set "
            "--base-dir to a folder containing those files."
        )

    with np.load(input_dir / f"{stem}embeddings.npz") as archive:
        vectors = np.asarray(archive["embeddings"], dtype=np.float32)
    with (input_dir / f"{stem}occurrences.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(vectors) != len(rows):
        raise ValueError(
            f"{model}: {len(vectors)} embeddings do not match {len(rows)} occurrence rows."
        )
    return normalize(vectors, norm="l2").astype(np.float32), rows


def summarize(
    vectors: np.ndarray,
    rows: list[dict[str, str]],
    labels: np.ndarray,
) -> dict[str, object]:
    noise_mask = labels == -1
    clustered_mask = ~noise_mask
    clustered_labels = labels[clustered_mask]
    clustered_rows = [row for row, keep in zip(rows, clustered_mask) if keep]
    counts = Counter(int(label) for label in labels)
    result: dict[str, object] = {
        "n_examples": int(len(labels)),
        "n_clusters": int(len(set(labels) - {-1})),
        "noise_count": int(noise_mask.sum()),
        "noise_proportion": float(noise_mask.mean()),
        "cluster_sizes": {
            str(label): count for label, count in sorted(counts.items()) if label != -1
        },
        "noise_counts_by_source": dict(Counter(
            source_category(row.get("source", ""))
            for row, is_noise in zip(rows, noise_mask) if is_noise
        )),
    }

    if len(np.unique(clustered_labels)) > 1 and len(clustered_labels) > len(np.unique(clustered_labels)):
        result["silhouette_cosine_non_noise"] = float(
            silhouette_score(vectors[clustered_mask], clustered_labels, metric="cosine")
        )
        result.update(source_cluster_metrics(clustered_rows, clustered_labels))
    else:
        result["silhouette_cosine_non_noise"] = None
        result["source_counts_by_cluster"] = {}
        result["source_cluster_association_cramers_v"] = None
    return result


def write_outputs(
    output_dir: Path,
    model: str,
    vectors: np.ndarray,
    rows: list[dict[str, str]],
    labels: np.ndarray,
    examples_per_cluster: int,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cluster_ids = np.unique(labels[labels != -1])
    centers = (
        normalize(
            np.stack([vectors[labels == label].mean(axis=0) for label in cluster_ids]),
            norm="l2",
        ).astype(np.float32)
        if len(cluster_ids)
        else np.empty((0, vectors.shape[1]), dtype=np.float32)
    )
    center_index = {int(label): index for index, label in enumerate(cluster_ids)}
    distances = np.full(len(labels), np.nan, dtype=np.float32)
    for index, (vector, label) in enumerate(zip(vectors, labels)):
        if label != -1:
            distances[index] = 1.0 - float(np.dot(vector, centers[center_index[int(label)]]))

    occurrence_path = output_dir / f"{model}_toi_occurrences.csv"
    with occurrence_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["cluster", "cosine_distance_to_center", "source", "line_number", "context"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, label, distance in zip(rows, labels, distances):
            writer.writerow({
                "cluster": int(label),
                "cosine_distance_to_center": "" if np.isnan(distance) else f"{distance:.6f}",
                "source": row.get("source", ""),
                "line_number": row.get("line_number", ""),
                "context": row.get("context", ""),
            })

    examples_path = output_dir / f"{model}_cluster_examples.csv"
    with examples_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["cluster", "rank", "cosine_distance_to_center", "source", "line_number", "context"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for label in cluster_ids:
            members = np.flatnonzero(labels == label)
            closest = members[np.argsort(distances[members])[:examples_per_cluster]]
            for rank, index in enumerate(closest, start=1):
                row = rows[index]
                writer.writerow({
                    "cluster": int(label),
                    "rank": rank,
                    "cosine_distance_to_center": f"{distances[index]:.6f}",
                    "source": row.get("source", ""),
                    "line_number": row.get("line_number", ""),
                    "context": row.get("context", ""),
                })

    coords = PCA(n_components=2, random_state=17).fit_transform(vectors)
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = np.where(labels == -1, -1, labels)
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=colors, cmap="tab10", s=35, alpha=0.8)
    ax.set_title(f"Contextual embeddings for ‘tôi’ — {model} (HDBSCAN, cosine)")
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    if len(cluster_ids):
        ax.legend(*scatter.legend_elements(), title="Cluster (-1 = noise)", loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / f"{model}_toi_clusters.png", dpi=180)
    plt.close(fig)

    np.savez_compressed(
        output_dir / f"{model}_toi_embeddings.npz",
        embeddings=vectors,
        cluster_labels=labels,
        centers=centers,
        center_cluster_ids=cluster_ids,
    )
    return summarize(vectors, rows, labels)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=Path("toi_embedding_results"))
    parser.add_argument("--min-cluster-size", type=int, default=30,
                        help="Smallest group HDBSCAN will retain as a cluster.")
    parser.add_argument("--min-samples", type=int, default=10,
                        help="Density conservativeness; larger values label more points as noise.")
    parser.add_argument("--examples-per-cluster", type=int, default=5)
    args = parser.parse_args()
    if args.min_cluster_size < 2 or args.min_samples < 1:
        parser.error("--min-cluster-size must be at least 2 and --min-samples at least 1")
    if args.examples_per_cluster < 1:
        parser.error("--examples-per-cluster must be at least 1")

    model_data = {model: load_model(args.base_dir, model) for model in MODELS}
    run_name = f"min_size_{args.min_cluster_size}_min_samples_{args.min_samples}"
    output_dir = args.base_dir / "hdbscan_cosine" / run_name
    metrics: dict[str, object] = {
        "algorithm": "sklearn.cluster.HDBSCAN",
        "metric": "cosine",
        "min_cluster_size": args.min_cluster_size,
        "min_samples": args.min_samples,
    }

    for model, (vectors, rows) in model_data.items():
        labels = HDBSCAN(
            min_cluster_size=args.min_cluster_size,
            min_samples=args.min_samples,
            metric="cosine",
            algorithm="brute",
        ).fit_predict(vectors)
        metrics[model] = write_outputs(
            output_dir, model, vectors, rows, labels, args.examples_per_cluster
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "clustering_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"Saved HDBSCAN cosine outputs under {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
