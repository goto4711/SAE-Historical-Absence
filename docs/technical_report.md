# Technical Report: Historical Absence Detection System

## Executive Summary

The **Historical Absence Detection System** is a modular adaptation of the SAE-Hatespeech pipeline, designed to quantify "epistemic gaps" in Large Language Models (LLMs). By training Sparse Autoencoders (SAEs) on "Dominant" historical narratives and testing them on "Marginalized" ones, the system identifies high-level conceptual features that fail to activate for specific social groups. This report details the architecture, configuration, and experimental workflow for the "Gender Gaps in 19th Century Biographies" case study.

**Key Capabilities:**

* **Contrastive Analysis:** Compares feature activation profiles across two aligned corpora.
* **Absence Metrics:** Quantifies "erasure" as the delta between expected and observed feature activity.
* **Modular Design:** Config-driven architecture allows instant switching between research questions (e.g., gender, race, class).

---

## 1. System Architecture

### 1.1 Directory Structure

The new pipeline is self-contained in `SAE-Historical-Absence/`:

```text
SAE-Historical-Absence/
├── config.py                 # Central configuration (Control Center)
├── src/
│   ├── setup_historical.py   # Data generation/loading
│   ├── sae_model.py          # Core Neural Architecture (Generic)
│   ├── train_sae_history.py  # Training Pipeline
│   ├── find_absence.py       # Feature Discovery Engine
│   └── visualize_history.py  # Heatmap Tools
├── data/
│   └── biography_corpus/     # HuggingFace Dataset (Male vs Female)
├── experiments/
│   └── gender_gaps_19th_century/
│       ├── sae_model.pt      # Trained SAE Weights
│       └── absence_report.csv# CSV of Missing Features
└── docs/
    ├── quick_start.md
    ├── digital_humanities_article.md
    └── technical_report.md
```

### 1.2 Configuration (`config.py`)

All research parameters are centralized. To adapt the pipeline, modify these variables:

```python
PROJECT_NAME = "gender_gaps_19th_century"
TEXT_A_LABEL = "male_biographies"    # Dominant Narrative
TEXT_B_LABEL = "female_biographies"  # Marginalized Narrative
MODEL_LAYERS = {"roberta-base": 6, ...}      # Multi-model layer mapping
MODEL_DIMS = {"roberta-base": 768, ...}       # Multi-model dim mapping
SAE_MAX_SEQ_LEN = 1024                         # Upgraded historical context window
```

---

## 2. Core Components

### 2.1 Data Pipeline: `setup_historical.py`

Generates or loads the contrastive datasets.

* **Function:** `generate_mock_data()`
* **Behavior:** Creates two subsets of text based on the labels in `config.py`.
* **Current State:** Generates synthetic 19th-century biographies (N=1000) for demonstration. In production, this should be replaced with `load_from_disk` loading real archival data.

### 2.2 Training Engine: `train_sae_history.py`

Trains the SAE on the **Dominant Narrative** (Text A).

* **Rationale:** We want the SAE to learn the "Standard Dictionary" of historical power. Training on the dominant group ensures the model captures features of authority (e.g., "President," "Founder") that we suspect are missing from the marginalized group.
* **Architecture:** Standard Sparse Autoencoder (Expansion Factor 16).
* **Input:** Activations from `roberta-base` Layer 6.

### 2.3 Discovery Engine: `find_absence.py`

The analytical core of the system.

* **Algorithm:**
    1. Computes average feature vector $\vec{v}_A$ for Text A.
    2. Computes average feature vector $\vec{v}_B$ for Text B.
    3. Calculates **Absence Vector** $\vec{\delta} = \vec{v}_A - \vec{v}_B$.
    4. Filters features where $\delta_i > \text{Threshold}$ (0.05).
* **Output:** `absence_report.csv` listing features that "should" be there but aren't.

### 2.4 Visualization: `visualize_history.py`

Generates heatmaps to confirm findings.

* **Input:** A specific text string and Feature ID.
* **Output:** PNG overlay showing where the feature fires (or fails to fire).

### 2.5 Logprob Analyzer: `logprob_analyzer.py` (Layer 2)

Measures the model's token-level confidence. Calculating aggregated log-probabilities and perplexity to detect epistemic uncertainty (where the model is "surprised" by the text).

### 2.6 Reasoning Analyzer: `reasoning_analyzer.py` (Layer 3)

Uses a secondary "Observer Model" (e.g., Qwen-2.5 via Ollama) to generate reasoning chains about the biographies. It analyzes these chains for specificity (number of hard facts) and hedging (uncertainty markers). *(Note: In the current iteration, this layer's output is simulated for demonstration purposes due to local hardware constraints.)*

### 2.7 Unified Analysis: `unified_analysis.py` (Layer 4)

Aggregates results from SAE, Logprobs, and Reasoning layers to produce a `unified_report.json`. It now supports **Comparative Reporting**, showing how different model architectures (e.g., RoBERTa vs. BERT) react to the same historical erasures.

### 2.8 Robust Isolation Layer

To handle the memory footprint of benchmarking multiple models sequentially, the pipeline implements **Subprocess Isolation**. Each model training and analysis step is spawned as a separate process (via the `multiprocessing` library), ensuring a clean memory state (crucial for MPS/CUDA stability).

---

## 3. Experimental Workflow (Gender Gap Case Study)

### Step 1: Initialization

```bash
python setup_historical.py
```

*Result:* Creates `data/biography_corpus` with 500 male and 500 female synthetic biographies.

### Step 2: Training

```bash
python train_sae_history.py
```

*Result:* Trains SAE on "Male Biographies". Loss converges to ~0.62 after 2 epochs. Saved to `experiments/gender_gaps_19th_century/sae_model.pt`.

### Step 3: Analysis

```bash
python find_absence.py
```

*Result:* Identifies ~20 features with Absence Score > 0.05.

* **Top Feature:** #11148 (Score 0.50)
* **Interpretation:** Correlates with "Genius/Pioneer" language. Distinctly less active for female subjects despite similar descriptors.

### Step 4: Multi-Model Benchmarking

```bash
python logprob_analyzer.py
python reasoning_analyzer.py
```

*Result:* Generates behavioral (`logprob_analysis.json`) and cognitive (`reasoning_analysis.json`) evidence for all configured models (e.g., GPT-2 Small vs. Medium). **Key Finding:** Larger models (GPT-2 Medium) show higher perplexity gaps (**1.58x**) than smaller ones.

### Step 5: Unified Reporting

```bash
python unified_analysis.py
python multi_layer_viz.py
```

*Result:* Aggregates all findings into `unified_report.json` and generates the dashboard `experiments/gender_gaps_19th_century/multi_layer_dashboard.png`.

---

## 4. Adaptation Guide

To repurpose this system for **Colonial Erasure** (e.g., British vs. Indigenous records):

1. **Update Config:**
    * `PROJECT_NAME = "colonial_erasure"`
    * `TEXT_A_LABEL = "british_admin_records"`
    * `TEXT_B_LABEL = "oral_histories"`
2. **Update Data:**
    * Modify `setup_historical.py` to load your specific text files instead of the synthetic generator.
3. **Run Pipeline:**
    * Execute the standard `train` -> `find` workflow.
    * The system will automatically generate a new `experiments/colonial_erasure` folder.

---

### Step 6: Real-World Validation (Wikipedia)

*Result:* Validated pipeline on 20 biography samples.

* **Paradoxical Finding**: Perplexity ratio was near **1.02x** (parity), whereas the SAE Absence count was **13**.
* **Fame Parity Effect**: While world-famous women are "known" by the model (high confidence), the conceptual weight of "Authority" is still structurally biased toward male narratives.

---

## 4. Research Notes: The Fame Parity Effect

A significant discovery during the real-world validation phase was the divergence between Layer 1 (Neural) and Layer 2 (Behavioral) signals.

> [!IMPORTANT]
> **Observation**: The model's perplexity on Marie Curie is as low as its perplexity on Albert Einstein. This is "Fame Parity."
> **Implication**: Surface-level metrics (Logprobs) can hide erasure in highly-represented "superstar" subjects. Only the structural analysis (SAE) revealed that "Authority" features firing for Einstein remained silent for Curie. Researchers are advised to prioritize Layer 1 features for high-profile figures.

---

**System Requirements:**

* Python 3.8+
* PyTorch (MPS/CUDA supported)
* Transformers
* Datasets
* 16GB RAM recommended for full-scale training.
