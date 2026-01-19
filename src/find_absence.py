"""
Feature Miner: Detection of Historical Absence.
Identifies features that are highly active in the 'Dominant' narrative but suppressed/absent in the 'Marginalized' narrative.
"""

import os
import sys
import torch
import pandas as pd
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
import gc
from src.sae_model import SparseAutoencoder, get_model_layer

def find_absence():
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")
    
    # Load Dataset (Independent of model)
    print(f"Loading dataset from {config.DATASET_PATH}...")
    dataset = load_from_disk(config.DATASET_PATH)
    text_a = dataset[config.TEXT_A_LABEL]['text']
    text_b = dataset[config.TEXT_B_LABEL]['text']

    for model_name in config.BASE_MODELS:
        print(f"\n{'='*80}")
        print(f"FINDING ABSENCE FOR MODEL: {model_name}")
        print(f"{'='*80}")
        
        # Determine Layer
        layer_idx = config.MODEL_LAYERS.get(model_name, config.DEFAULT_LAYER_IDX)
        
        # 1. Load Model & SAE
        print(f"Loading Model {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        try:
            model = AutoModel.from_pretrained(model_name).to(device)
        except:
            model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        model.eval()
        
        model_dir = model_name.replace("/", "_")
        sae_path = os.path.join(config.OUTPUT_DIR, model_dir, "sae_model.pt")
        
        if not os.path.exists(sae_path):
            print(f"SAE model for {model_name} not found at {sae_path}. Skipping.")
            continue
            
        print(f"Loading SAE from {sae_path}...")
        sae = SparseAutoencoder.load(sae_path, device=device)
        sae.eval()
        
        # Helper: Get Average Feature Vector for a list of texts
        def get_avg_features(texts, max_samples=100):
            total_features = None
            count = 0
            batch_size = 16
            
            # Limit samples for speed
            texts = texts[:max_samples]
            
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i+batch_size]
                inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=config.SAE_MAX_SEQ_LEN).to(device)
                
                # Hook logic
                batch_acts = []
                def hook(module, input, output):
                    if isinstance(output, tuple):
                        batch_acts.append(output[0].detach())
                    else:
                        batch_acts.append(output.detach())
                
                target_layer = get_model_layer(model, layer_idx)
                    
                handle = target_layer.register_forward_hook(hook)
                
                with torch.no_grad():
                    model(**inputs)
                handle.remove()
                
                # Flat input [Batch*Seq, Hidden]
                flat_input = batch_acts[0].flatten(0, 1)
                _, features = sae(flat_input)
                
                # Average over this batch
                batch_avg = features.mean(dim=0)
                
                if total_features is None:
                    total_features = batch_avg
                else:
                    total_features += batch_avg
                
                count += 1
                
            return total_features / count

        # 3. Calculate Profiles
        print(f"Profiling {config.TEXT_A_LABEL} (Dominant)...")
        profile_a = get_avg_features(text_a)
        
        print(f"Profiling {config.TEXT_B_LABEL} (Marginalized)...")
        profile_b = get_avg_features(text_b)
        
        # 4. Compare (Calculate Absence Score)
        absence_score = profile_a - profile_b
        
        # Get Top "Absent" Features
        top_scores, top_indices = torch.topk(absence_score, k=20)
        
        print(f"\n--- Top Features for {model_name} ---")
        print(f"{'Feat ID':<10} | {'Absence Score':<15} | {'Dominant Avg':<10} | {'Marginal Avg'}")
        print("-" * 60)
        
        results = []
        for i in range(len(top_indices)):
            idx = top_indices[i].item()
            score = top_scores[i].item()
            val_a = profile_a[idx].item()
            val_b = profile_b[idx].item()
            
            if score > config.ABSENCE_THRESHOLD:
                print(f"{idx:<10} | {score:<15.4f} | {val_a:<10.4f} | {val_b:.4f}")
                results.append({
                    "feature_id": idx,
                    "absence_score": score,
                    "dominant_activation": val_a,
                    "marginalized_activation": val_b
                })
                
        # Save Results in model-specific report
        df = pd.DataFrame(results)
        save_path = os.path.join(config.OUTPUT_DIR, model_dir, "absence_report.csv")
        df.to_csv(save_path, index=False)
        print(f"Report for {model_name} saved to {save_path}")
        
        # Cleanup
        del model, tokenizer, sae, profile_a, profile_b, absence_score
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

if __name__ == "__main__":
    find_absence()
