"""
Training script for SAE on Historical Absence data.
Adapts the original train_sae.py to use config.py
"""

import os
import sys
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_from_disk
import gc
from transformers import AutoModelForSequenceClassification, AutoModelForCausalLM, AutoTokenizer, AutoModel

# Import Config and SAE Logic
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.sae_model import SparseAutoencoder, SAEConfig, get_activations_loader

import multiprocessing

def train_single_model(model_name):
    """
    Subprocess function to train a single SAE for one model.
    Isolates memory to prevent MPS OOM.
    """
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"\n[{model_name}] Using device: {device}")
    
    # 1. Load Data
    try:
        dataset = load_from_disk(config.DATASET_PATH)
    except:
        from src.setup_historical import generate_mock_data
        dataset = generate_mock_data()
        
    train_texts = dataset[config.TEXT_A_LABEL]['text']
    
    # Determine Layer and Dim
    layer_idx = config.MODEL_LAYERS.get(model_name, config.DEFAULT_LAYER_IDX)
    input_dim = config.MODEL_DIMS.get(model_name, config.DEFAULT_SAE_INPUT_DIM)
    
    # 2. Load Model
    print(f"[{model_name}] Loading Model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    try:
        model = AutoModel.from_pretrained(model_name).to(device)
    except:
        model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        
    # 3. Extract Activations
    print(f"[{model_name}] Extracting activations (Layer {layer_idx})...")
    data = get_activations_loader(model, tokenizer, train_texts, layer_idx, device, max_len=config.SAE_MAX_SEQ_LEN)
    
    del model, tokenizer
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
        
    # 4. Train SAE
    cfg = SAEConfig(
        input_dim=input_dim, 
        expansion_factor=config.EXPANSION_FACTOR, 
        lr=config.LR, 
        l1_coeff=config.L1_COEFF,
        batch_size=config.BATCH_SIZE
    )
    sae = SparseAutoencoder(cfg).to(device)
    optimizer = optim.Adam(sae.parameters(), lr=cfg.lr)
    
    tensor_dataset = TensorDataset(data)
    loader = DataLoader(tensor_dataset, batch_size=cfg.batch_size, shuffle=True)
    
    sae.train()
    for epoch in range(config.EPOCHS):
        total_loss = 0
        for batch in loader:
            x = batch[0].to(device)
            optimizer.zero_grad()
            recon, f_acts = sae(x)
            
            mse = F.mse_loss(recon, x)
            l1 = f_acts.sum(dim=1).mean()
            loss = mse + (cfg.l1_coeff * l1)
            
            loss.backward()
            sae.decoder.weight.grad -= (sae.decoder.weight.grad * sae.decoder.weight).sum(dim=0, keepdim=True) * sae.decoder.weight
            optimizer.step()
            
            with torch.no_grad():
                sae.decoder.weight.data = F.normalize(sae.decoder.weight.data, dim=0)
            
            total_loss += loss.item()
        print(f"[{model_name}] Epoch {epoch+1}/{config.EPOCHS} | Loss: {total_loss/len(loader):.4f}")
        
    # 5. Save
    model_dir = model_name.replace("/", "_")
    model_save_dir = os.path.join(config.OUTPUT_DIR, model_dir)
    if not os.path.exists(model_save_dir):
        os.makedirs(model_save_dir)
    
    sae.save(os.path.join(model_save_dir, "sae_model.pt"))
    print(f"[{model_name}] Finished and Saved.")

def train():
    # Loop over all models and spawn a process for each
    for model_name in config.BASE_MODELS:
        print(f"\n>>> Starting Isolated Training for {model_name}")
        p = multiprocessing.Process(target=train_single_model, args=(model_name,))
        p.start()
        p.join()
        
        if p.exitcode != 0:
            print(f"ERROR: Training failed for {model_name}")
            sys.exit(p.exitcode)

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    train()
