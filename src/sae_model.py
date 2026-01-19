
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification

class SAEConfig:
    def __init__(self, input_dim=768, expansion_factor=16, lr=3e-4, l1_coeff=3e-3, batch_size=32, **kwargs):
        self.input_dim = input_dim
        self.expansion_factor = expansion_factor
        self.hidden_dim = input_dim * expansion_factor
        self.lr = lr
        self.l1_coeff = l1_coeff
        self.batch_size = batch_size

class SparseAutoencoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.input_dim = config.input_dim
        self.hidden_dim = config.hidden_dim

        self.encoder = nn.Linear(self.input_dim, self.hidden_dim)
        self.encoder.bias.data.zero_()
        
        self.decoder = nn.Linear(self.hidden_dim, self.input_dim)
        
        with torch.no_grad():
            self.decoder.weight.data.normal_(0, 1)
            self.decoder.weight.data = F.normalize(self.decoder.weight.data, dim=0)
            self.decoder.bias.data.zero_()

    def forward(self, x):
        x_centered = x - self.decoder.bias
        feature_acts = F.relu(self.encoder(x_centered))
        reconstruction = self.decoder(feature_acts)
        return reconstruction, feature_acts

    @classmethod
    def load(cls, path, device='cpu'):
        checkpoint = torch.load(path, map_location=device)
        config = SAEConfig(**checkpoint['config'])
        model = cls(config)
        model.load_state_dict(checkpoint['state_dict'])
        return model.to(device)

    def save(self, path):
        torch.save({
            'config': self.config.__dict__,
            'state_dict': self.state_dict()
        }, path)

def get_model_layer(model, layer_idx):
    """
    Returns the specific layer module for hooking.
    """
    if hasattr(model, 'roberta'):
        return model.roberta.encoder.layer[layer_idx]
    if hasattr(model, 'bert'):
        return model.bert.encoder.layer[layer_idx]
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return model.model.layers[layer_idx]
    if hasattr(model, 'encoder') and hasattr(model.encoder, 'layer'):
        return model.encoder.layer[layer_idx]
    # Fallback or error
    raise ValueError(f"Could not automatically find layer {layer_idx} for model type {type(model)}")

def get_activations_loader(model, tokenizer, text_list, layer_idx, device, max_len=128):
    """
    Architecture-agnostic activation extraction.
    """
    model.eval()
    activations = []
    
    try:
        hook_layer = get_model_layer(model, layer_idx)
    except ValueError:
        # Fallback attempts could go here
        raise

    def hook_fn(module, input, output):
        # Case A: Output is tuple (hidden_states,)
        if isinstance(output, tuple):
            act = output[0]
        else:
            act = output
        activations.append(act.detach().cpu())

    handle = hook_layer.register_forward_hook(hook_fn)
    
    # Process batches
    # Reduced batch size for safety, especially with 7B models
    batch_size = 4 if "Mistral" in str(type(model)) or "Llama" in str(type(model)) else 16
    
    for i in range(0, len(text_list), batch_size):
        batch_texts = text_list[i : i + batch_size]
        
        # Tokenizer params need to be careful with Llama (no padding token usually)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        # Defensive check for model max positions
        model_limit = getattr(model.config, "max_position_embeddings", max_len)
        actual_max_len = min(max_len, model_limit)
            
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=actual_max_len).to(device)
        
        with torch.no_grad():
            model(**inputs)
            
    handle.remove()
    
    if not activations:
        # Need to return shape [0, hidden_dim]
        # We need hidden dim from model config
        hidden_dim = model.config.hidden_size
        return torch.empty(0, hidden_dim)

    # Flatten logic
    flat_activations = [act.flatten(0, 1) for act in activations]
    full_tensor = torch.cat(flat_activations, dim=0)
    
    return full_tensor
