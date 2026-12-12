#!/usr/bin/env python3
"""Cluster saved “tôi” embeddings using average-linkage cosine distance."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from cluster_saved_embeddings import cluster_metrics


MODELS = ("bert", "bamibert")


def load_model(base_dir: Path, model: str) -> tuple[np.ndarray, list[dict[str, str]]]:
    filename_stem = f"{model}_toi_"
    input_dir = next(
        (
            candidate
            for candidate in (
                base_dir,
                base_dir / "seed_17",
                base_dir / "consensus_17_23_42",
            )
            if (candidate / f"{filename_stem}embeddings.npz").is_file()
            and (candidate / f"{filename_stem}occurrences.csv").is_file()
        ),
        None,
    )
    if input_dir is None:
        raise FileNotFoundError(
            f"Could not find matching {model} embeddings and occurrence CSV in {base_dir}, "
            "seed_17, or consensus_17_23_42. Run the embedding script first, or set "
            "--base-dir to a folder containing those files."
        )

    archive_path = input_dir / f"{filename_stem}embeddings.npz"
    rows_path = input_dir / f"{filename_stem}occurrences.csv"
    with np.load(archive_path) as archive:
        vectors = np.asarray(archive["embeddings"], dtype=np.float32)
    with rows_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(vectors) != len(rows):
        raise ValueError(
            f"{model}: {len(vectors)} embeddings do not match {len(rows)} occurrence rows."
        )
    return normalize(vectors, norm="l2").astype(np.float32), rows


def write_run(
    output_dir: Path,
    model: str,
    vectors: np.ndarray,
    rows: list[dict[str, str]],
    labels: np.ndarray,
    cluster_count: int,
    examples_per_cluster: int,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cluster_ids = np.unique(labels)
    centers = normalize(
        np.stack([vectors[labels == label].mean(axis=0) for label in cluster_ids]),
        norm="l2",
    ).astype(np.float32)
    center_index = {int(label): index for index, label in enumerate(cluster_ids)}
    distances = np.asarray([
        1.0 - float(np.dot(vector, centers[center_index[int(label)]]))
        for vector, label in zip(vectors, labels)
    ])

    occurrence_path = output_dir / f"{model}_toi_occurrences.csv"
    with occurrence_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["cluster", "cosine_distance_to_center", "source", "line_number", "context"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, label, distance in zip(rows, labels, distances):
            writer.writerow({
                "cluster": int(label),
                "cosine_distance_to_center": f"{distance:.6f}",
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
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=35, alpha=0.8)
    ax.set_title(f"Contextual embeddings for ‘tôi’ — {model} (average cosine, k={cluster_count})")
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.legend(*scatter.legend_elements(), title="Cluster", loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / f"{model}_toi_clusters.png", dpi=180)
    plt.close(fig)

    np.savez_compressed(
        output_dir / f"{model}_toi_embeddings.npz",
        embeddings=vectors,
        cluster_labels=labels,
        centers=centers,
    )

    metrics = cluster_metrics(vectors, labels, rows)
    metrics["silhouette_cosine"] = float(silhouette_score(vectors, labels, metric="cosine"))
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=Path("toi_embedding_results"))
    parser.add_argument("--cluster-counts", nargs="+", type=int, default=[4],
                        help="One or more cluster counts to compare (default: 4).")
    parser.add_argument("--examples-per-cluster", type=int, default=5)
    args = parser.parse_args()

    if any(count < 2 for count in args.cluster_counts):
        parser.error("all cluster counts must be at least 2")
    if args.examples_per_cluster < 1:
        parser.error("--examples-per-cluster must be at least 1")

    model_data = {model: load_model(args.base_dir, model) for model in MODELS}
    smallest_sample = min(len(vectors) for vectors, _ in model_data.values())
    if any(count >= smallest_sample for count in args.cluster_counts):
        parser.error("each cluster count must be smaller than the number of occurrences")

    output_root = args.base_dir / "agglomerative_cosine"
    all_metrics: dict[str, object] = {}
    for cluster_count in sorted(set(args.cluster_counts)):
        run_dir = output_root / f"k_{cluster_count}"
        for model, (vectors, rows) in model_data.items():
            labels = AgglomerativeClustering(
                n_clusters=cluster_count,
                metric="cosine",
                linkage="average",
            ).fit_predict(vectors)
            all_metrics[f"{model}/k_{cluster_count}"] = write_run(
                run_dir, model, vectors, rows, labels, cluster_count,
                args.examples_per_cluster,
            )

    output_root.mkdir(parents=True, exist_ok=True)
    metrics_path = output_root / "clustering_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(all_metrics, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"Saved average-linkage cosine clustering outputs under {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
