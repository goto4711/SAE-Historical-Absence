import os
import argparse
import torch
import torch.nn.functional as F
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from transformers import AutoModelForSequenceClassification, AutoModelForCausalLM, AutoTokenizer
from sae_model import SparseAutoencoder, get_model_layer
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

def visualize(args):
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")
    
    # 1. Load Model & Tokenizer
    print(f"Loading Model {args.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(args.model_name).to(device)
    except Exception:
        print("Falling back to CausalLM loading...")
        model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    
    # 2. Load SAE
    print(f"Loading SAE from {args.sae_path}...")
    sae_model_path = os.path.join(args.sae_path, "sae_model.pt")
    sae = SparseAutoencoder.load(sae_model_path, device=device)
    sae.eval()
    
    # 3. Process Text
    print(f"\nAnalyzing Text: \"{args.text}\"")
    inputs = tokenizer(args.text, return_tensors="pt", padding=True, truncation=True, max_length=config.SAE_MAX_SEQ_LEN).to(device)
    
    activations = []
    def hook_fn(module, input, output):
        # Handle tuple output
        if isinstance(output, tuple):
            act = output[0]
        else:
            act = output
        activations.append(act.detach())
            
    layer = get_model_layer(model, args.layer_idx)
    handle = layer.register_forward_hook(hook_fn)
    
    with torch.no_grad():
        model(**inputs)
    handle.remove()
    
    act = activations[0].squeeze(0) # [Seq, Dim]
    
    # 4. Pass through SAE
    _, features = sae(act) # [Seq, d_sae]
    
    # 5. Select Top Features to Visualize
    if args.feature_ids:
        # User specified features
        top_indices = torch.tensor(args.feature_ids).to(device)
    else:
        # Auto-detect strongest
        sent_features = features.sum(dim=0)
        top_vals, top_indices = torch.topk(sent_features, k=args.top_k)
    
    # 6. Prepare Data for Heatmap
    tokens = [tokenizer.decode(t).replace('Ġ', '').strip() for t in inputs['input_ids'][0]]
    
    # Extract activation matrix for top features [Seq, K]
    top_acts = features[:, top_indices].detach().cpu().numpy().T # [K, Seq]
    
    # Create DataFrame
    feature_labels = [f"Feat #{idx.item()}" for idx in top_indices]
    df = pd.DataFrame(top_acts, index=feature_labels, columns=tokens)
    
    # 7. Plot
    plt.figure(figsize=(12, 6))
    sns.heatmap(df, annot=True, cmap="viridis", fmt=".2f")
    plt.title(f"SAE Feature Activations: '{args.text}'")
    plt.tight_layout()
    
    save_path = os.path.join(args.output_dir, "heatmap.png")
    plt.savefig(save_path)
    print(f"Heatmap saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--sae_path", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--layer_idx", type=int, default=6)
    parser.add_argument("--top_k", type=int, default=5, help="Number of top features to show")
    parser.add_argument("--feature_ids", type=int, nargs='+', help="Specific feature IDs to visualize")
    
    args = parser.parse_args()
    visualize(args)
