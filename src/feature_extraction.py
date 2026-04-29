"""
feature_extraction.py
=====================
Phase 1: Petri Net Discovery and Time-Dependent Pair Extraction
Phase 2: Activity Vector and Max Timing Vector Construction

Part of: Multi-Perspective Process Mining Without Resource Logs
Authors: Kajal Kumari, Aryan Paul — IIITA
"""

import pm4py
import pandas as pd
import numpy as np


def extract_time_dependent_pairs(log):
    """
    Discovers a Petri Net via the Inductive Miner and traverses it
    backwards to find all time-dependent activity pairs D.

    A pair (t, t') belongs to D if t' can causally precede t
    in the discovered net structure.

    Parameters
    ----------
    log : pm4py event log or pd.DataFrame

    Returns
    -------
    time_dependent_pairs : set of tuples (activity_label, preceding_label)
    """
    print("Discovering Petri net to extract time-dependent pairs...")
    net, initial_marking, final_marking = pm4py.discover_petri_net_inductive(log)
    visible_transitions = {t for t in net.transitions if t.label is not None}
    time_dependent_pairs = set()

    def get_preceding_visible(transition, visited):
        if transition in visited:
            return set()
        visited.add(transition)
        preceding = set()
        for arc_in in transition.in_arcs:
            place = arc_in.source
            for arc_in_place in place.in_arcs:
                t_prev = arc_in_place.source
                if t_prev.label is not None:
                    preceding.add(t_prev.label)
                else:
                    preceding.update(get_preceding_visible(t_prev, visited))
        return preceding

    for t in visible_transitions:
        preceding_labels = get_preceding_visible(t, set())
        for p_label in preceding_labels:
            time_dependent_pairs.add((t.label, p_label))

    print(f"  Found {len(time_dependent_pairs)} time-dependent pairs.")
    return time_dependent_pairs


def extract_feature_vectors(log_df, time_dependent_pairs):
    """
    Constructs the Activity Vector and Max Timing Vector for each trace.

    Activity Vector a_c[k]  = count of activity a_k in trace c
    Max Timing Vector τ_c[(i,j)] = max elapsed hours between t_j and t_i
                                   for pair (t_i, t_j) in D, within trace c

    Parameters
    ----------
    log_df : pd.DataFrame
        Event log as a dataframe with columns:
        'case:concept:name', 'concept:name', 'time:timestamp',
        and optionally 'org:resource'.
    time_dependent_pairs : set of tuples

    Returns
    -------
    feature_df : pd.DataFrame
        One row per trace with columns:
        ['trace_id', 'activity_vector', 'timing_vector', 'actual_resource']
    """
    print("Extracting Activity Vectors and Max Timing Vectors...")
    activity_list = sorted(log_df["concept:name"].unique().tolist())
    pair_list = sorted(list(time_dependent_pairs))
    grouped = log_df.groupby("case:concept:name")
    trace_data = []

    for case_id, group in grouped:
        group = group.sort_values("time:timestamp")
        records = group.to_dict("records")
        n_events = len(records)

        # Activity Vector
        activity_counts = group["concept:name"].value_counts().to_dict()
        activity_vector = [activity_counts.get(act, 0) for act in activity_list]

        # Max Timing Vector
        max_durations = {pair: 0.0 for pair in pair_list}
        for i in range(n_events):
            for j in range(i):
                pair = (records[i]["concept:name"], records[j]["concept:name"])
                if pair in time_dependent_pairs:
                    duration = (
                        records[i]["time:timestamp"] - records[j]["time:timestamp"]
                    ).total_seconds() / 3600.0
                    if duration > max_durations[pair]:
                        max_durations[pair] = duration

        timing_vector = [max_durations[pair] for pair in pair_list]

        # Ground truth resource (if available)
        if "org:resource" in group.columns:
            resources = group["org:resource"].dropna().tolist()
            primary_resource = (
                max(set(resources), key=resources.count) if resources else "UNKNOWN"
            )
        else:
            primary_resource = "UNKNOWN"

        trace_data.append(
            {
                "trace_id": case_id,
                "activity_vector": activity_vector,
                "timing_vector": timing_vector,
                "actual_resource": primary_resource,
            }
        )

    print(f"  Extracted features for {len(trace_data)} traces.")
    return pd.DataFrame(trace_data)
