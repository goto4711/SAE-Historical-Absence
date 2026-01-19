# Running on Snellius Supercomputer (SLURM + vLLM)

This document provides the technical specification for running the 4-layer Historical Absence Detection system on the SURF Snellius supercomputer, taking advantage of NVIDIA A100 GPUs and high-throughput inference via **vLLM**.

## 1. System Requirements

* **Partition:** `gpu` (for A100 availability)
* **Memory:** 60GB per node recommended for RoBERTa + SAE + vLLM co-location.
* **Time:** Default max 120 hours, but our pipeline typically runs in 1-4 hours for synthetic datasets.

## 2. Environment Setup

All dependencies must run from a virtual environment. Use the provided batch script to install the environment on a GPU node:

```bash
# Submit the installation job
sbatch install_snellius.sh
```

This creates a `venv` directory and installs `torch`, `transformers`, `dspy-ai`, and `vllm` optimized for Snellius's CUDA environment.

## 3. Reasoning Layer: API vs Local vLLM

The Reasoning Layer (Layer 3) can be executed using either local inference on the compute node or via external APIs.

### A. Local vLLM Server (High Performance)

The `run_snellius.sh` script automatically manages a local vLLM instance on the A100 GPU.

**Manual Launch (for interactive testing):**
If you want to start the server manually on a compute node:

```bash
source venv/bin/activate
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000 &
```

### B. External API Access (OpenAI, Gemini, Sonnet)

To use commercial LLMs for the reasoning analysis, you must provide your API keys.

1. Create a file named `keys.env` in the project root:

    ```bash
    OPENAI_API_KEY=your_key_here
    GEMINI_API_KEY=your_key_here
    ANTHROPIC_API_KEY=your_key_here
    ```

2. Update `config.py` to point to the desired model (e.g., `gpt-4o` or `gemini-1.5-pro`).

3. The `src/reasoning_analyzer.py` script automatically detects these keys and switches to the respective API provider via `dspy`.

## 4. Advanced Configuration

### Multi-Model Comparison

You can benchmark multiple reasoning models simultaneously by listing them in `config.py`:

```python
"reasoning_models": ["qwen2.5:0.5b", "mistral", "llama3"]
```

The pipeline will iterate through each model, gracefully skipping any that are unavailable.

### Multilingual Support

The pipeline is architecture-agnostic. To analyze non-English texts:

1. **Metric Model:** Switch `MODEL_NAME` in `config.py` to a multilingual base (e.g., `xlm-roberta-base`).
2. **Reasoning Model:** Use a multilingual LLM (e.g., `qwen2.5`, `gpt-4o`).
3. **Prompts:** Translate `REASONING_CONFIG["question_templates"]` into the target language.

### Input Constraints

* **Encoding:** All input data must be **UTF-8** encoded.
* **Token Limit:** SAE training currently uses a context window of **1024 tokens** (configurable via `SAE_MAX_SEQ_LEN` in `config.py`). Update this if analyzing significantly longer documents.

## 5. Job Submission

The `run_snellius.sh` script is the primary execution entry point. It activates the virtual environment and runs the full 4-layer analysis.

```bash
# Submit the main analysis job
sbatch run_snellius.sh
```

## 5. SLURM Directives Reference

Based on [SURF wiki](https://servicedesk.surf.nl/wiki/spaces/WIKI/pages/30660221/SLURM+batch+system), the following options are used:

| Option | Value | Description |
| :--- | :--- | :--- |
| `-p` | `gpu` | Selects GPU nodes (A100) |
| `--gpus` | `1` | Total GPUs requested |
| `-t` | `04:00:00` | Wall-clock time limit |
| `--mem` | `60G` | Memory allocation |
| `-c` | `18` | CPUs allocated (for data loading/vLLM) |

## 6. Troubleshooting

* **Module Conflicts:** If you encounter `ImportError` related to GLV or CUDA, ensure you are using the `module load 2023` toolchain throughout.
* **vLLM Port:** If port 8000 is taken, modify the `VLLM_PORT` variable in `run_snellius.sh`.
* **GPU Memory:** If you experience OOM (Out of Memory), decrease `--gpu-memory-utilization` in the script.
