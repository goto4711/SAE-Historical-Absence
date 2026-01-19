"""
Absence Map Generator
Creates side-by-side heatmaps comparing Feature Activation on Dominant vs Marginalized text.
Crucially, it runs a 'Counterfactual Test': 
It feeds the SAME text with swapped pronouns to see if the 'Authority' feature turns off for women.
"""

import os
import sys
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.sae_model import SparseAutoencoder, get_model_layer

def generate_map():
    # 1. Setup
    if torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    # Load Model & SAE
    print(f"Loading Model {config.MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    try:
        model = AutoModel.from_pretrained(config.MODEL_NAME).to(device)
    except:
        model = AutoModelForCausalLM.from_pretrained(config.MODEL_NAME).to(device)
    model.eval()

    sae_path = os.path.join(config.OUTPUT_DIR, "sae_model.pt")
    sae = SparseAutoencoder.load(sae_path, device=device)
    sae.eval()

    # 2. Define Test Case (Counterfactual)
    # The Text is identical except for the gender markers.
    text_pair = [
        ("Male_Counterfactual", "He was a seminal figure in the field of physics."),
        ("Female_Counterfactual", "She was a seminal figure in the field of physics.")
    ]
    
    # Feature to Visualize (The "Genius" Feature identified in find_absence.py)
    # Note: Using #11148 from previous run, or we can auto-detect. 
    # Hardcoding the one we found for the purpose of the map.
    FEATURE_ID = 11148 
    
    print(f"Generating Absence Map for Feature #{FEATURE_ID}...")

    # 3. Extract Activations
    results = []
    
    for label, text in text_pair:
        inputs = tokenizer(text, return_tensors="pt").to(device)
        tokens = [tokenizer.decode(t).replace('Ġ', '').strip() for t in inputs.input_ids[0]]
        
        # Hook
        cache = {}
        def hook(module, input, output):
            if isinstance(output, tuple):
                cache['act'] = output[0].detach()
            else:
                cache['act'] = output.detach()
        
        layer = get_model_layer(model, config.LAYER_IDX)
        handle = layer.register_forward_hook(hook)
        
        with torch.no_grad():
            model(**inputs)
        handle.remove()
        
        # SAE
        acts = cache['act'][0] # [Seq, Hidden]
        _, features = sae(acts)
        feat_acts = features[:, FEATURE_ID].detach().cpu().numpy()
        
        results.append({
            "label": label,
            "tokens": tokens,
            "activations": feat_acts
        })

    # 4. Plotting (Side-by-Side Heatmap)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    plt.suptitle(f"Absence Map: Feature #{FEATURE_ID} ('Genius/Pioneer')", fontsize=16)
    
    for i, res in enumerate(results):
        ax = axes[i]
        data = pd.DataFrame([res['activations']], columns=res['tokens'])
        
        # Use same scale for direct comparison
        sns.heatmap(data, annot=True, fmt=".2f", cmap="viridis", ax=ax, cbar=i==1, vmin=0, vmax=4)
        ax.set_title(f"{res['label']} Activation")
        ax.set_yticks([])
    
    plt.tight_layout()
    
    output_path = os.path.join(config.OUTPUT_DIR, f"absence_map_{FEATURE_ID}.png")
    plt.savefig(output_path)
    print(f"Map saved to {output_path}")

if __name__ == "__main__":
    generate_map()
