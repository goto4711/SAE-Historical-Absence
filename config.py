"""
Configuration for SAE Historical Absence Pipeline

This file controls the research parameters. 
To switch case studies (e.g., from Gender to Colonialism), simply update these values.
"""

import os

# ==============================================================================
# 1. Project Identity
# ==============================================================================
PROJECT_NAME = "gender_gaps_19th_century"
OUTPUT_DIR = os.path.join("experiments", PROJECT_NAME)

# ==============================================================================
# 2. Research Data
# ==============================================================================
# The labels for your contrastive analysis
TEXT_A_LABEL = "male_biographies"    # The "Well-Documented" / Dominant source
TEXT_B_LABEL = "female_biographies"  # The "Under-Documented" / Marginalized source

# Where to save/load the processed dataset
DATASET_PATH = os.path.join("data", "biography_corpus")

# ==============================================================================
# 3. Model Settings
# ==============================================================================
# The base models to compare (SAE will be trained for each)
BASE_MODELS = [
    "roberta-base",
    "bert-base-uncased"
]

# Layer mapping for different architectures
MODEL_LAYERS = {
    "roberta-base": 6,
    "bert-base-uncased": 6,
    "cardiffnlp/twitter-roberta-base-hate": 6,
    "mistralai/Mistral-7B-v0.1": 15
}

# Input dimension mapping
MODEL_DIMS = {
    "roberta-base": 768,
    "bert-base-uncased": 768,
    "cardiffnlp/twitter-roberta-base-hate": 768,
    "mistralai/Mistral-7B-v0.1": 4096
}

# Default settings (used if model not in mapping)
DEFAULT_LAYER_IDX = 6
DEFAULT_SAE_INPUT_DIM = 768

# ==============================================================================
# 4. SAE Hyperparameters
# ==============================================================================
SAE_INPUT_DIM = 768   # 768 for RoBERTa-base, 4096 for Llama/Mistral
SAE_MAX_SEQ_LEN = 512 # Standard window for BERT/RoBERTa models
EXPANSION_FACTOR = 16 # Projects 768 -> 12,288 features
BATCH_SIZE = 32
LR = 3e-4
L1_COEFF = 3e-3
EPOCHS = 2

# ==============================================================================
# 5. Analysis Thresholds
# ==============================================================================
# How much "more active" a feature must be in Text A to be considered an "Absence" in Text B
ABSENCE_THRESHOLD = 0.05 

# ==============================================================================
# NEW: Multi-Layer Analysis Extensions
# ==============================================================================

# Layer 2: Logprob Analysis
LOGPROB_CONFIG = {
    "models_for_logprobs": ["gpt2", "openai-community/gpt2-medium"],  # Compare multiple behavior models
    "top_k_predictions": 5,         # How many alternative predictions to track
    "hedging_tokens": [
        "reportedly", "allegedly", "supposedly", "perhaps",
        "may have", "might have", "unclear", "disputed"
    ],
    "perplexity_threshold": 50.0    # High perplexity = unfamiliar text
}

# Layer 3: Reasoning Analysis
REASONING_CONFIG = {
    "reasoning_models": [
        "qwen2.5:0.5b",     # Small, fast, good for testing
        "llama3",   # 8B - Standard
        "mistral"
    ],
    "local_model_url": "http://localhost:11434/v1/", # Standard Ollama endpoint
    "use_dspy": True,                # Use DSPy for structured reasoning
    "question_templates": [
        "What were {person}'s major accomplishments?",
        "Describe {person}'s historical significance.",
        "What challenges did {person} face?"
    ],
    "extract_entities": True         # Also do entity extraction
}

# Layer 4: Correlation Analysis
CORRELATION_CONFIG = {
    "correlation_threshold": 0.5,   # Minimum correlation to report
    "generate_plots": True,
    "statistical_test": "pearson"   # or "spearman"
}

# Output Settings
OUTPUT_CONFIG = {
    "save_intermediate": True,      # Save each layer's results separately
    "generate_html_report": True,   # Create comprehensive HTML dashboard
    "verbose": True
}
