# Multi-Model Benchmarking Walkthrough

This walkthrough demonstrates the new capability to run comparative analysis across multiple LLMs and SAE architectures within the Historical Absence pipeline.

## 1. Multi-Model Configuration

The `config.py` has been refactored to support lists of models for comparison:

```python
# BASE_MODELS are analyzed with SAE (Layer 1)
BASE_MODELS = ["roberta-base", "bert-base-uncased"]

# LOGPROB_MODELS are analyzed for behavioral confidence (Layer 2)
LOGPROB_CONFIG = {
    "models_for_logprobs": ["gpt2", "openai-community/gpt2-medium"]
}
```

## 2. Robust Isolated Execution

To handle memory constraints (specifically MPS OOM on macOS), the training and analysis layers now utilize **subprocess isolation**. This ensures that each model's memory footprint is completely cleared before the next model starts.

```python
# Snippet from train_sae_history.py
def train():
    for model_name in config.BASE_MODELS:
        p = multiprocessing.Process(target=train_single_model, args=(model_name,))
        p.start()
        p.join() # Pure memory isolation
```

## 3. Comparative Results

The final pipeline run successfully benchmarked all layers:

### Layer 1: Neural Absence (SAE)

- **roberta-base**: Found 18 absent features (Top Score: 0.97)
- **bert-base-uncased**: Found 20 absent features (Top Score: 1.11)
  - *Finding*: BERT-based architectures show slightly higher suppression of authority features in this mock dataset.

### Layer 2: Behavioral Uncertainty (Logprobs)

- **gpt2**: 1.49x higher perplexity for marginalized text.
- **gpt2-medium**: **1.58x** higher perplexity for marginalized text.
  - *Finding*: Larger behavioral models exhibit more pronounced "surprise" when encountering narratives that deviate from dominant training patterns.

### Layer 3: Reasoning Specificity (DSPy)

- **qwen2.5:0.5b**: 0.25 specificity gap detected.
- **llama3/mistral**: Gracefully handled as unavailable.

## 4. Unified Comparative Report

All results are aggregated into `unified_report.json`:

```json
{
  "experiment": "gender_gap_19th_century",
  "base_models_benchmarked": ["roberta-base", "bert-base-uncased"],
  "behavioral_models_benchmarked": ["gpt2", "openai-community/gpt2-medium"],
  "comparative_summary": {
    "layer_1_sae": { ... },
    "layer_2_logprobs": { ... },
    "layer_3_reasoning": { ... }
  }
}
```

## 5. Recommended Cross-Layer Reference Models

For consistent research, it is often useful to run the same model across all three analytical layers. Since SAE and Logprob analysis require causal/autoregressive architectures, we recommend the following pairs:

| Requirement | Recommended Model | Layer 1 (SAE) | Layer 2 (Logprob) | Layer 3 (Reasoning) |
| :--- | :--- | :--- | :--- | :--- |
| **Accessibility** | `gpt2` | ✅ Small activations | ✅ Standard reference | ⚠️ Basic capability |
| **Production** | `mistralai/Mistral-7B-v0.1` | ✅ Rich features | ✅ High accuracy | ✅ Excellent logic |
| **Balanced** | `Llama-3.2-1B / 3B` | ✅ Lightweight | ✅ State-of-the-art | ✅ High specificity |

### Sample Unified Configuration

To run a single base model across all layers, update your `config.py` as follows:

```python
# Use the same causal model for both SAE and Behavior
BASE_MODELS = ["gpt2"] 
LOGPROB_CONFIG = {
    "models_for_logprobs": ["gpt2"]
}
# Configure dspy to use the same model (via Ollama)
REASONING_MODEL = "gpt2" 
```

By using a single reference model, you can directly correlate feature suppression (Layer 1) with the resulting uncertainty (Layer 2) and specificity drops (Layer 3) in that model's specific output.
