"""
Layer 2: Logprob Analysis
Measures token-level prediction confidence to detect epistemic uncertainty.
"""

import sys
import os
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import gc

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from config import LOGPROB_CONFIG, TEXT_A_LABEL, TEXT_B_LABEL

class LogprobAnalyzer:
    """Analyzes prediction confidence for historical texts."""
    
    def __init__(self, model_name=None):
        self.model_name = model_name or LOGPROB_CONFIG["model_for_logprobs"]
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
             self.device = "mps"
        else:
             self.device = "cpu"
        
        print(f"Loading {self.model_name} for logprob analysis on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto"
        ).to(self.device)
        self.model.eval()
        
    def analyze_biography(self, text, label):
        """
        Analyze a single biography.
        
        Args:
            text: Biography text
            label: "male_biographies" or "female_biographies"
            
        Returns:
            Dict with logprob metrics
        """
        logprobs = self._get_token_logprobs(text)
        
        return {
            "label": label,
            "text_preview": text[:100],
            "mean_logprob": self._compute_mean_logprob(logprobs),
            "perplexity": self._compute_perplexity(logprobs),
            "min_logprob": min(step["actual_logprob"] for step in logprobs),
            "logprob_variance": self._compute_variance(logprobs),
            "hedging_count": self._count_hedging_tokens(logprobs),
            #"confidence_trajectory": [step["actual_logprob"] for step in logprobs], # Could be large
            "trouble_spots": self._find_low_confidence_tokens(logprobs)
        }
    
    def _get_token_logprobs(self, text):
        """Token-by-token logprob analysis with sequence length safety."""
        # Defensive check for model max positions
        model_limit = self.model.config.n_positions if hasattr(self.model.config, "n_positions") else 1024
        
        inputs = self.tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=model_limit
        ).to(self.device)
        
        input_ids = inputs.input_ids[0]
        
        with torch.no_grad():
            outputs = self.model(inputs.input_ids)
            logits = outputs.logits[0]
        
        results = []
        # logits[i] predicts input_ids[i+1]
        for i in range(len(input_ids) - 1):
            current_token_id = input_ids[i]
            actual_next_token_id = input_ids[i+1]
            
            step_logits = logits[i]
            log_probs = F.log_softmax(step_logits, dim=-1)
            
            actual_token_log_prob = log_probs[actual_next_token_id].item()
            top_k_log_probs, top_k_ids = torch.topk(
                log_probs, LOGPROB_CONFIG["top_k_predictions"]
            )
            
            results.append({
                "current_token": self.tokenizer.decode(current_token_id),
                "actual_next_token": self.tokenizer.decode(actual_next_token_id),
                "actual_logprob": actual_token_log_prob,
                "top_predictions": [
                    {
                        "token": self.tokenizer.decode(top_k_ids[j]),
                        "logprob": top_k_log_probs[j].item()
                    }
                    for j in range(LOGPROB_CONFIG["top_k_predictions"])
                ]
            })
        
        return results
    
    def _compute_mean_logprob(self, logprobs):
        """Average confidence across all tokens."""
        if not logprobs: return 0.0
        return sum(s["actual_logprob"] for s in logprobs) / len(logprobs)
    
    def _compute_perplexity(self, logprobs):
        """Perplexity = exp(-mean_logprob)."""
        import math
        mean_lp = self._compute_mean_logprob(logprobs)
        try:
            return math.exp(-mean_lp)
        except OverflowError:
            return float('inf')
    
    def _compute_variance(self, logprobs):
        """Variance in token confidence."""
        import statistics
        lps = [s["actual_logprob"] for s in logprobs]
        return statistics.variance(lps) if len(lps) > 1 else 0.0
    
    def _count_hedging_tokens(self, logprobs):
        """Count uncertainty markers in top predictions."""
        count = 0
        hedging = LOGPROB_CONFIG["hedging_tokens"]
        
        for step in logprobs:
            for pred in step["top_predictions"]:
                if any(h in pred["token"].lower() for h in hedging):
                    count += 1
        return count
    
    def _find_low_confidence_tokens(self, logprobs, threshold=-5.0):
        """Find tokens where model struggled."""
        return [
            {
                "position": i,
                "token": step["actual_next_token"],
                "logprob": step["actual_logprob"]
            }
            for i, step in enumerate(logprobs)
            if step["actual_logprob"] < threshold
        ]

def compare_male_vs_female_logprobs(dataset, analyzer=None):
    """
    Compare logprob patterns between male and female biographies.
    """
    if analyzer is None:
        analyzer = LogprobAnalyzer()
    
    male_results = []
    female_results = []
    
    # Analyze male biographies
    # Using small subset for speed in demo/verification
    male_data = dataset[TEXT_A_LABEL]['text'][:20] 
    print(f"Analyzing {len(male_data)} male biographies...")
    for text in male_data:
        result = analyzer.analyze_biography(text, TEXT_A_LABEL)
        male_results.append(result)
    
    # Analyze female biographies
    female_data = dataset[TEXT_B_LABEL]['text'][:20]
    print(f"Analyzing {len(female_data)} female biographies...")
    for text in female_data:
        result = analyzer.analyze_biography(text, TEXT_B_LABEL)
        female_results.append(result)
    
    # Compute comparative statistics
    def _avg(values):
        return sum(values) / len(values) if values else 0.0

    comparison = {
        "male_biographies": {
            "avg_mean_logprob": _avg([r["mean_logprob"] for r in male_results]),
            "avg_perplexity": _avg([r["perplexity"] for r in male_results]),
            "avg_hedging_count": _avg([r["hedging_count"] for r in male_results]),
            "avg_variance": _avg([r["logprob_variance"] for r in male_results])
        },
        "female_biographies": {
            "avg_mean_logprob": _avg([r["mean_logprob"] for r in female_results]),
            "avg_perplexity": _avg([r["perplexity"] for r in female_results]),
            "avg_hedging_count": _avg([r["hedging_count"] for r in female_results]),
            "avg_variance": _avg([r["logprob_variance"] for r in female_results])
        }
    }
    
    # Calculate gaps
    comparison["gaps"] = {
        "perplexity_ratio": (
            comparison["female_biographies"]["avg_perplexity"] / 
            max(comparison["male_biographies"]["avg_perplexity"], 1e-9)
        ),
        "confidence_gap": (
            comparison["male_biographies"]["avg_mean_logprob"] - 
            comparison["female_biographies"]["avg_mean_logprob"]
        ),
        "hedging_ratio": (
            comparison["female_biographies"]["avg_hedging_count"] / 
            max(comparison["male_biographies"]["avg_hedging_count"], 1e-9)
        )
    }
    
    return {
        "comparison": comparison,
        # "male_results": male_results, # Don't save full text dump to avoid big files
        # "female_results": female_results
    }

if __name__ == "__main__":
    from datasets import load_from_disk
    
    print("Loading biography dataset...")
    try:
        dataset = load_from_disk(config.DATASET_PATH)
    except:
        dataset = load_from_disk(os.path.join("..", config.DATASET_PATH))
    
    all_results = {}
    
    # Loop over all behavioral models
    for model_name in LOGPROB_CONFIG["models_for_logprobs"]:
        print(f"\n{'='*80}")
        print(f"LOGPROB ANALYSIS FOR MODEL: {model_name}")
        print(f"{'='*80}")
        
        analyzer = LogprobAnalyzer(model_name=model_name)
        model_results = compare_male_vs_female_logprobs(dataset, analyzer=analyzer)
        all_results[model_name] = model_results["comparison"]
        
        print(f"[{model_name}] ✅ Analysis complete.")
        print(f"  Female biographies have {all_results[model_name]['gaps']['perplexity_ratio']:.2f}x higher perplexity")
        
        # Cleanup
        del analyzer
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    
    # Save multi-model results
    if not os.path.exists(config.OUTPUT_DIR):
        os.makedirs(config.OUTPUT_DIR)
        
    output_path = os.path.join(config.OUTPUT_DIR, "logprob_analysis.json")
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✅ All logprob results saved to {output_path}")
