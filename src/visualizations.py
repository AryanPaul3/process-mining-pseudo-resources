"""
visualizations.py
=================
Academic-quality visualizations for the pseudo-resource mining pipeline.

Plots produced:
  1. Fragmentation Heatmap
  2. Behavioral Signatures (stacked bar)
  3. Metrics Contrast (grouped bar)
  4. Specialization Scatter (bubble chart)
  5. Model Quality Heatmap
  6. Dumbbell Charts (fitness and precision)

Part of: Multi-Perspective Process Mining Without Resource Logs
Authors: Kajal Kumari, Aryan Paul — IIITA
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ── 1. Fragmentation Heatmap ──────────────────────────────────────────────────
def plot_fragmentation_heatmap(results_df, top_n=20, save_path=None):
    """Heatmap: top-N actual resources vs. discovered pseudo-resource clusters."""
    valid_df = results_df[results_df["pseudo_resource_id"] != -1]
    top_resources = valid_df["actual_resource"].value_counts().nlargest(top_n).index
    filtered = valid_df[valid_df["actual_resource"].isin(top_resources)]
    crosstab = pd.crosstab(filtered["actual_resource"], filtered["pseudo_resource_id"])

    plt.figure(figsize=(16, 9))
    sns.set_theme(style="white")
    sns.heatmap(
        crosstab, cmap="YlOrRd", annot=True, fmt="d",
        linewidths=0.5, cbar_kws={"label": "Number of Traces"},
    )
    plt.title(
        f"Trace Distribution: Top {top_n} Actual Resources vs. Discovered Clusters",
        fontsize=16, pad=20,
    )
    plt.xlabel("Discovered Pseudo-Resource ID (DBSCAN Clusters)", fontsize=12, labelpad=15)
    plt.ylabel("Actual Resource (Ground Truth)", fontsize=12, labelpad=15)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── 2. Behavioral Signatures ──────────────────────────────────────────────────
def plot_behavioral_signatures(log_df, results_df, save_path=None):
    """Stacked bar chart: activity distribution per top-5 pseudo-resource."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    valid_df = results_df[results_df["pseudo_resource_id"] != -1].copy()
    top_clusters = valid_df["pseudo_resource_id"].value_counts().nlargest(5).index

    log_df = log_df.copy()
    valid_df = valid_df.copy()
    log_df["case:concept:name"] = log_df["case:concept:name"].astype(str)
    valid_df["trace_id"] = valid_df["trace_id"].astype(str)
    merged = log_df.merge(
        valid_df[["trace_id", "pseudo_resource_id"]],
        left_on="case:concept:name", right_on="trace_id",
    )
    filtered = merged[merged["pseudo_resource_id"].isin(top_clusters)]
    counts = filtered.groupby(["pseudo_resource_id", "concept:name"]).size().unstack(fill_value=0)
    pcts = counts.div(counts.sum(axis=1), axis=0) * 100
    top_acts = pcts.sum(axis=0).nlargest(8).index

    fig, ax = plt.subplots(figsize=(12, 7))
    pcts[top_acts].plot(kind="bar", stacked=True, colormap="tab10", ax=ax,
                        edgecolor="black", linewidth=0.5)
    ax.set_title("Behavioral Signatures: Activity Distribution Across Top 5 Pseudo-Resources",
                 pad=20, fontweight="bold")
    ax.set_xlabel("Pseudo-Resource ID", fontweight="bold")
    ax.set_ylabel("Activity Percentage (%)", fontweight="bold")
    ax.legend(title="Activity", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.xticks(rotation=0)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── 3. Metrics Contrast Bar Chart ─────────────────────────────────────────────
def plot_metrics_contrast(baseline_metrics, clustered_metrics, save_path=None):
    """Grouped bar chart: baseline vs. proposed method (fitness, precision, F1)."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    labels = ["Fitness", "Precision", "F1 Score"]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    r1 = ax.bar(x - width / 2, list(baseline_metrics), width,
                label="Inductive Miner Baseline", color="#A9A9A9", edgecolor="black")
    r2 = ax.bar(x + width / 2, list(clustered_metrics), width,
                label="Proposed Method (Pseudo-Resources)", color="#2C7BB6", edgecolor="black")

    ax.set_ylabel("Score (0.0 – 1.0)", fontweight="bold")
    ax.set_title("Model Quality: Inductive Miner Baseline vs. Proposed Method",
                 pad=20, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.legend(loc="lower right")

    for rect in list(r1) + list(r2):
        h = rect.get_height()
        ax.annotate(f"{h:.2f}",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── 4. Specialization Scatter Plot ────────────────────────────────────────────
def plot_specialization_scatter(metrics_df, save_path=None):
    """Bubble scatter: original precision vs. cross-fitness, sized by trace count."""
    valid_df = metrics_df[metrics_df["Cross_Fitness"] != "Failed"].copy()
    for col in ["Cross_Fitness", "Original_Precision", "n_traces"]:
        valid_df[col] = valid_df[col].astype(float)

    plt.figure(figsize=(12, 8))
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    scatter = sns.scatterplot(
        data=valid_df, x="Original_Precision", y="Cross_Fitness",
        size="n_traces", sizes=(400, 2000), alpha=0.7,
        hue="Cluster_ID", palette="tab20", legend=False, edgecolor="black",
    )
    for i in range(len(valid_df)):
        scatter.text(
            valid_df["Original_Precision"].iloc[i],
            valid_df["Cross_Fitness"].iloc[i],
            int(valid_df["Cluster_ID"].iloc[i]),
            ha="center", va="center", size="medium", color="black", weight="bold",
        )
    plt.title("Cluster Specialization: Original Precision vs. Cross-Fitness",
              pad=20, fontweight="bold", fontsize=16)
    plt.xlabel("Original Precision (Strictness)", fontweight="bold")
    plt.ylabel("Cross-Fitness (Generalization)", fontweight="bold")
    plt.axhline(y=0.8, color="red", linestyle="--", alpha=0.3)
    plt.axvline(x=0.8, color="red", linestyle="--", alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── 5. Model Quality Heatmap ──────────────────────────────────────────────────
def plot_model_quality_heatmap(metrics_df, save_path=None):
    """Heatmap: per-cluster fitness, precision, F1, cross-fitness, cross-precision."""
    df = metrics_df[metrics_df["Cross_Fitness"] != "Failed"].copy()
    cols = ["Original_Fitness", "Original_Precision", "Original_F1",
            "Cross_Fitness", "Cross_Precision"]
    for col in cols:
        df[col] = df[col].astype(float)
    df["Cluster_ID"] = df["Cluster_ID"].astype(int)
    df = df.sort_values("Cluster_ID", ascending=False)

    heatmap_df = df.set_index("Cluster_ID")[cols]
    heatmap_df.columns = ["Orig\nFitness", "Orig\nPrecision", "Orig\nF1",
                           "Cross\nFitness", "Cross\nPrecision"]

    sns.set_theme(style="white", context="paper", font_scale=1.1)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(heatmap_df, cmap="YlGnBu", annot=True, fmt=".3f",
                linewidths=1, linecolor="white",
                cbar_kws={"label": "Metric Score (0 – 1)"}, ax=ax)
    ax.set_title("Process Model Quality Metrics Matrix", pad=20,
                 fontweight="bold", fontsize=14)
    ax.set_ylabel("Pseudo-Resource ID", fontweight="bold")
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ── 6. Dumbbell Charts ────────────────────────────────────────────────────────
def plot_dumbbell_charts(metrics_df, save_path=None):
    """Side-by-side dumbbell plots: original vs. cross fitness and precision."""
    df = metrics_df[metrics_df["Cross_Fitness"] != "Failed"].copy()
    for col in ["Original_Fitness", "Original_Precision",
                "Cross_Fitness", "Cross_Precision"]:
        df[col] = df[col].astype(float)
    df["Cluster_ID"] = df["Cluster_ID"].astype(int)
    df = df.sort_values("Cluster_ID", ascending=False)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), sharey=True)

    for ax, o_col, x_col, title in [
        (ax1, "Original_Fitness", "Cross_Fitness", "Generalization Drop: Fitness"),
        (ax2, "Original_Precision", "Cross_Precision", "Generalization Impact: Precision"),
    ]:
        xmin = np.minimum(df[o_col], df[x_col])
        xmax = np.maximum(df[o_col], df[x_col])
        ax.hlines(y=df["Cluster_ID"].astype(str), xmin=xmin, xmax=xmax,
                  color="gray", alpha=0.5, linewidth=2, zorder=1)
        ax.scatter(df[o_col], df["Cluster_ID"].astype(str),
                   color="#2C7BB6", s=120, label="Original (Internal)", zorder=2)
        ax.scatter(df[x_col], df["Cluster_ID"].astype(str),
                   color="#D7191C", s=120, label="Cross-Evaluation (Full Log)", zorder=2)
        ax.set_title(title, pad=15, fontweight="bold", fontsize=14)
        ax.set_xlabel("Score", fontweight="bold")
        ax.legend(loc="lower left")

    ax1.set_ylabel("Pseudo-Resource ID", fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
