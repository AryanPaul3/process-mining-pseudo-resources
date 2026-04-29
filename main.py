"""
main.py
=======
End-to-end runner for the Pseudo-Resource Mining Pipeline.

Usage:
    python main.py

Edit the CONFIG section below to point to your event log
and adjust DBSCAN parameters per dataset.

Part of: Multi-Perspective Process Mining Without Resource Logs
Authors: Kajal Kumari, Aryan Paul — IIITA
"""

import pm4py
import pandas as pd

from src.feature_extraction import extract_time_dependent_pairs, extract_feature_vectors
from src.clustering import run_dbscan_clustering
from src.evaluation import evaluate_baseline, evaluate_clusters
from src.visualizations import (
    plot_fragmentation_heatmap,
    plot_behavioral_signatures,
    plot_metrics_contrast,
    plot_specialization_scatter,
    plot_model_quality_heatmap,
    plot_dumbbell_charts,
)

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG — edit these values before running
# ──────────────────────────────────────────────────────────────────────────────
LOG_FILE_PATH = "data/BPI_Challenge_2013_closed_problems.xes.gz"

# DBSCAN hyperparameters (tune per dataset):
#   BPI 2012 → eps=0.40, min_pts=100
#   BPI 2013 → eps=0.05, min_pts=5
#   Sepsis   → eps=0.40, min_pts=10
DBSCAN_EPS = 0.05
DBSCAN_MIN_PTS = 5
# ──────────────────────────────────────────────────────────────────────────────


def main():
    # ── Phase 0: Load Data ────────────────────────────────────────────────────
    print("=" * 60)
    print("PHASE 0: Loading Event Log")
    print("=" * 60)
    log = pm4py.read_xes(LOG_FILE_PATH)
    log_df = log if isinstance(log, pd.DataFrame) else pm4py.convert_to_dataframe(log)
    print(f"  Loaded {log_df['case:concept:name'].nunique()} traces, "
          f"{len(log_df)} events.")

    # ── Phase 1 & 2: Feature Extraction ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("PHASES 1–2: Feature Extraction")
    print("=" * 60)
    dependent_pairs = extract_time_dependent_pairs(log_df)
    feature_df = extract_feature_vectors(log_df, dependent_pairs)

    # ── Phase 3: Clustering ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PHASE 3: DBSCAN Clustering")
    print("=" * 60)
    results_df, V_agg = run_dbscan_clustering(
        feature_df, eps_val=DBSCAN_EPS, min_pts=DBSCAN_MIN_PTS
    )

    # ── Phase 4: Evaluation ───────────────────────────────────────────────────
    baseline_metrics = evaluate_baseline(log_df)
    metrics_df, clustered_metrics = evaluate_clusters(log_df, results_df)

    print("\n\nFULL METRICS TABLE:")
    print(metrics_df.round(4).fillna("Failed").to_string(index=False))

    # ── Phase 5: Visualizations ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PHASE 5: Generating Visualizations")
    print("=" * 60)

    plot_fragmentation_heatmap(results_df, top_n=20)
    plot_behavioral_signatures(log_df, results_df)
    plot_metrics_contrast(baseline_metrics, clustered_metrics)
    plot_specialization_scatter(metrics_df)
    plot_model_quality_heatmap(metrics_df)
    plot_dumbbell_charts(metrics_df)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
