"""
evaluation.py
=============
Phase 4: Baseline Evaluation and Per-Cluster Conformance Metrics

Computes:
  - Original Metrics  : fitness and precision of N_k on cluster sub-log C_k
  - Cross-Evaluation  : fitness and precision of N_k on the entire log L
  - Weighted averages : trace-count-weighted means over all non-noise clusters

Part of: Multi-Perspective Process Mining Without Resource Logs
Authors: Kajal Kumari, Aryan Paul — IIITA
"""

import os
import pandas as pd
import pm4py


def evaluate_baseline(log_df):
    """
    Evaluates the unclustered Inductive Miner baseline on the full log.

    Parameters
    ----------
    log_df : pd.DataFrame

    Returns
    -------
    baseline_fitness, baseline_precision, baseline_f1 : float
    """
    print("\n" + "=" * 55)
    print("BASELINE: Inductive Miner on Full (Unclustered) Log")
    print("=" * 55)

    net, im, fm = pm4py.discover_petri_net_inductive(log_df)

    fit_dict = pm4py.fitness_token_based_replay(log_df, net, im, fm)
    baseline_fit = fit_dict["log_fitness"]
    baseline_prec = pm4py.precision_token_based_replay(log_df, net, im, fm)

    baseline_f1 = 0.0
    if baseline_fit + baseline_prec > 0:
        baseline_f1 = (
            2 * baseline_fit * baseline_prec / (baseline_fit + baseline_prec)
        )

    print(f"  Total Traces : {log_df['case:concept:name'].nunique()}")
    print(f"  Fitness      : {baseline_fit:.4f}")
    print(f"  Precision    : {baseline_prec:.4f}")
    print(f"  F1 Score     : {baseline_f1:.4f}")

    return baseline_fit, baseline_prec, baseline_f1


def evaluate_clusters(log_df, results_df, output_dir="outputs/petri_nets"):
    """
    For each discovered pseudo-resource cluster:
      1. Discovers an Inductive Miner Petri net N_k on the cluster sub-log.
      2. Saves the Petri net visualization to output_dir.
      3. Computes original metrics (N_k vs C_k).
      4. Computes cross-evaluation metrics (N_k vs full log L).

    Parameters
    ----------
    log_df : pd.DataFrame
        Full event log.
    results_df : pd.DataFrame
        Output of run_dbscan_clustering(); contains 'pseudo_resource_id'.
    output_dir : str
        Directory for saving Petri net images.

    Returns
    -------
    metrics_df : pd.DataFrame
        Per-cluster metrics table.
    clustered_metrics : tuple (weighted_fitness, weighted_precision, weighted_f1)
    """
    print("\n" + "=" * 55)
    print("PHASE 4: Per-Cluster Petri Net Discovery and Evaluation")
    print("=" * 55)

    os.makedirs(output_dir, exist_ok=True)

    log_df = log_df.copy()
    results_df = results_df.copy()
    log_df["case:concept:name"] = log_df["case:concept:name"].astype(str)
    results_df["trace_id"] = results_df["trace_id"].astype(str)

    merged_df = log_df.merge(
        results_df[["trace_id", "pseudo_resource_id"]],
        left_on="case:concept:name",
        right_on="trace_id",
        how="inner",
    )

    valid_clusters = sorted(
        [c for c in merged_df["pseudo_resource_id"].unique() if c != -1]
    )
    print(f"  Evaluating {len(valid_clusters)} clusters...\n")

    metrics_data = []

    for cluster_id in valid_clusters:
        cluster_df = merged_df[merged_df["pseudo_resource_id"] == cluster_id]
        n_traces = cluster_df["case:concept:name"].nunique()

        net, im, fm = pm4py.discover_petri_net_inductive(cluster_df)
        pm4py.save_vis_petri_net(
            net, im, fm, f"{output_dir}/cluster_{cluster_id:02d}_model.png"
        )

        orig_fit = orig_prec = cross_fit = cross_prec = None

        try:
            o = pm4py.fitness_token_based_replay(cluster_df, net, im, fm)
            orig_fit = o["log_fitness"]
            orig_prec = pm4py.precision_token_based_replay(cluster_df, net, im, fm)
        except Exception:
            pass

        try:
            c = pm4py.fitness_token_based_replay(log_df, net, im, fm)
            cross_fit = c["log_fitness"]
            cross_prec = pm4py.precision_token_based_replay(log_df, net, im, fm)
        except Exception:
            pass

        orig_f1 = 0.0
        if orig_fit and orig_prec and (orig_fit + orig_prec > 0):
            orig_f1 = 2 * orig_fit * orig_prec / (orig_fit + orig_prec)

        metrics_data.append(
            {
                "Cluster_ID": cluster_id,
                "n_traces": n_traces,
                "Original_Fitness": orig_fit,
                "Original_Precision": orig_prec,
                "Original_F1": orig_f1,
                "Cross_Fitness": cross_fit,
                "Cross_Precision": cross_prec,
            }
        )
        print(f"  Cluster {cluster_id:>2} ({n_traces:>5} traces) — done.")

    metrics_df = pd.DataFrame(metrics_data)

    valid = metrics_df.dropna(subset=["Original_Fitness", "Original_Precision"])
    total = valid["n_traces"].sum()
    w_fit = (valid["Original_Fitness"] * valid["n_traces"]).sum() / total
    w_prec = (valid["Original_Precision"] * valid["n_traces"]).sum() / total
    w_f1 = (2 * w_fit * w_prec / (w_fit + w_prec)) if (w_fit + w_prec) > 0 else 0.0

    print("\n" + "-" * 55)
    print("WEIGHTED AVERAGES (non-noise clusters)")
    print("-" * 55)
    print(f"  Traces Modelled : {total}")
    print(f"  Fitness         : {w_fit:.4f}")
    print(f"  Precision       : {w_prec:.4f}")
    print(f"  F1 Score        : {w_f1:.4f}")

    return metrics_df, (w_fit, w_prec, w_f1)
