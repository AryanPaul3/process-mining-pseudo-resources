# Multi-Perspective Process Mining Without Resource Logs
### Inferring Pseudo-Resources via Behavioral Clustering

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PM4Py](https://img.shields.io/badge/PM4Py-2.7%2B-green.svg)](https://pm4py.fit.fraunhofer.de/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)

---

## Overview

This repository contains the full implementation for the paper:

> **"Multi-Perspective Process Mining Without Resource Logs: Inferring Pseudo-Resources via Behavioral Clustering"**  
> Kajal Kumari, Aryan Paul — Dept. of Information Technology, IIITA

Many real-world event logs lack explicit resource attributes (`org:resource`), making organizational process mining infeasible. This project presents a fully automated pipeline that infers **pseudo-resources** — behaviorally coherent trace groups — using only activity names and timestamps.

The pipeline:
1. Mines a Petri net to discover causal activity pairs
2. Constructs dual feature vectors (Activity Vector + Max Timing Vector) per trace
3. Clusters traces using DBSCAN on L2-normalized feature space
4. Evaluates per-cluster process models using original and cross-evaluation conformance metrics

---

## Repository Structure

```
process-mining-pseudo-resources/
│
├── data/                          # Place your .xes / .xes.gz event logs here
│   └── .gitkeep
│
├── notebooks/
│   └── pseudo_resource_mining.ipynb   # Full walkthrough notebook
│
├── src/
│   ├── feature_extraction.py      # Phase 1 & 2: Petri net + feature vectors
│   ├── clustering.py              # Phase 3: DBSCAN clustering
│   ├── evaluation.py              # Phase 4: Conformance metrics + export
│   └── visualizations.py          # All academic plot functions
│
├── outputs/
│   ├── petri_nets/                # Auto-generated per-cluster Petri net images
│   └── .gitkeep
│
├── main.py                        # End-to-end pipeline runner
├── requirements.txt               # All Python dependencies
├── .gitignore
└── README.md
```

---

## Datasets

The following publicly available benchmark event logs were used. Download them and place inside the `data/` folder.

| Dataset | Domain | Traces | Events | Activities | Download |
|---|---|---|---|---|---|
| BPI Challenge 2012 | Loan Applications | 13,087 | 262,200 | 24 | [4TU Link](https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f) |
| BPI Challenge 2013 | IT Incident Management | 1,487 | 6,660 | 7 | [4TU Link](https://doi.org/10.4121/uuid:a7ce5c55-03a7-4583-b855-98b86e1a2b07) |
| Sepsis Cases | Healthcare / Clinical | 1,050 | 15,214 | 16 | [4TU Link](https://doi.org/10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460) |

> **Note:** These logs are publicly available for research purposes. They are not included in this repository due to licensing restrictions.

---

## Installation

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/process-mining-pseudo-resources.git
cd process-mining-pseudo-resources
```

**2. Create a virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

---

## Usage

### Option A — Run the full pipeline via script

Edit the `log_file_path` variable at the bottom of `main.py` to point to your downloaded `.xes` or `.xes.gz` file, then run:

```bash
python main.py
```

### Option B — Step through the Jupyter Notebook

```bash
jupyter notebook notebooks/pseudo_resource_mining.ipynb
```

The notebook walks through each phase with explanations, intermediate outputs, and inline visualizations.

---

## Results Summary

| Dataset | Baseline F1 | Proposed F1 | Precision Gain |
|---|---|---|---|
| BPI Challenge 2012 | 0.228 | **0.792** | +0.527 (+408%) |
| BPI Challenge 2013 | 0.885 | **0.901** | +0.026 (+3.3%) |
| Sepsis Cases | 0.410 | **0.569** | +0.140 (+54%) |

All clusters across all datasets achieved **perfect original fitness (1.000)**, confirming the Inductive Miner always produces replayable models on homogeneous sub-logs.

---

## Visualizations Produced

The pipeline automatically generates the following plots:

| Plot | Description |
|---|---|
| Fragmentation Heatmap | Trace distribution across actual resources vs. discovered clusters |
| Behavioral Signatures | Stacked bar chart of activity distribution per pseudo-resource |
| Metrics Contrast Chart | Fitness / Precision / F1 baseline vs. proposed method |
| Specialization Scatter Plot | Original precision vs. cross-fitness bubble chart per cluster |
| Model Quality Heatmap | Per-cluster conformance metrics matrix |
| Dumbbell Charts | Original vs. cross-evaluation fitness and precision per cluster |

---

## Key Parameters

| Parameter | Default | Description |
|---|---|---|
| `eps_val` | 0.05–0.40 | DBSCAN neighborhood radius (tuned per dataset) |
| `min_pts` | 5–100 | Minimum samples for a dense region (tuned per dataset) |

Parameters were selected via grid search over `ε ∈ {0.03, 0.05, 0.1, 0.3, 0.4, 0.5}` and `min_samples ∈ {3, 5, 10, 50, 100, 200}`.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{kumari2024pseudoresource,
  title     = {Multi-Perspective Process Mining Without Resource Logs:
               Inferring Pseudo-Resources via Behavioral Clustering},
  author    = {Kumari, Kajal and Paul, Aryan},
  booktitle = {Proceedings of the IEEE International Conference},
  year      = {2024},
  institution = {Indian Institute of Information Technology, Allahabad}
}
```

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## Acknowledgements

- [PM4Py](https://pm4py.fit.fraunhofer.de/) — Process mining library
- [4TU Research Data](https://data.4tu.nl/) — Benchmark event log repository
- IEEE Task Force on Process Mining
