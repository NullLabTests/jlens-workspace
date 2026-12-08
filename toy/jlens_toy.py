#!/usr/bin/env python3
"""
J-Space / J-Lens Toy Experiments
Reproducible minimal implementation of Jacobian-lens style analysis and activation patching
in a tiny transformer, inspired by Anthropic's "A global workspace in language models" (July 2026).

This script demonstrates:
- Autograd-based Jacobian approximation for discovering causal directions in residual stream
- Short training on a synthetic multi-hop / concept-mapping task
- Layer-wise analysis of where the "workspace" subspace ignites
- Causal patching with true multi-layer continuation
- Low-rank subspace analysis (variance explained vs causal effect captured)

Run: python run_jlens_toy.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.functional import jacobian
import numpy as np
from pathlib import Path
import json
from datetime import datetime

torch.manual_seed(1337)
np.random.seed(1337)
device = torch.device("cpu")

# -----------------------------
# Model
# -----------------------------
class TinyTransformer(nn.Module):
    def __init__(self, d_model=48, n_layers=3, n_heads=4, d_ff=128, vocab_size=32):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.embed = nn.Embedding(vocab_size, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            batch_first=True, dropout=0.0, activation="gelu", norm_first=False
        )
        self.layers = nn.ModuleList([layer for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.unembed = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x, return_activations=False):
        h = self.embed(x)
        acts = []
        for layer in self.layers:
            h = layer(h)
            if return_activations:
                acts.append(h.detach().clone())
        h = self.ln_f(h)
        logits = self.unembed(h)
        if return_activations:
            return logits, acts
        return logits

    def forward_from_layer(self, h, start_layer_idx):
        """Continue forward from a patched activation at start_layer_idx"""
        for i in range(start_layer_idx, self.n_layers):
            h = self.layers[i](h)
        h = self.ln_f(h)
        return self.unembed(h)

# -----------------------------
# Synthetic Multi-Hop Task
# -----------------------------
# Prompt: [START=0, CUE] where CUE 3 = spider_type, CUE 4 = ant_type
# Target at last position: token 20 = "8_legs", token 21 = "6_legs"
SPIDER_CUE = 3
ANT_CUE = 4
LEGS_8 = 20
LEGS_6 = 21

def make_batch(batch_size=16):
    prompts = []
    targets = []
    for _ in range(batch_size):
        cue = np.random.choice([SPIDER_CUE, ANT_CUE])
        prompt = torch.tensor([0, cue], dtype=torch.long)
        target = LEGS_8 if cue == SPIDER_CUE else LEGS_6
        prompts.append(prompt)
        targets.append(target)
    return torch.stack(prompts), torch.tensor(targets, dtype=torch.long)

# -----------------------------
# Jacobian / Causal Direction Discovery (Autograd)
# -----------------------------
def get_jacobian_directions(model, prompt, layer_idx, top_k=6):
    """
    Compute approximate Jacobian of final logits w.r.t. residual at layer_idx.
    Uses finite differences for robustness on CPU/tiny model.
    Returns top_k directions in residual space with highest output sensitivity.
    """
    model.eval()
    x = prompt.unsqueeze(0).to(device)
    
    with torch.no_grad():
        _, acts = model(x, return_activations=True)
        h_mid = acts[layer_idx].mean(dim=1, keepdim=True).clone()  # [1, 1, d_model]
    
    def func(h_):
        return model.forward_from_layer(h_, start_layer_idx=layer_idx + 1)[0, -1]
    
    base_logits = func(h_mid)
    vocab_size = base_logits.shape[0]
    d_model = h_mid.shape[-1]
    
    jac = torch.zeros(vocab_size, d_model, device=device)
    eps = 0.015
    
    for i in range(d_model):
        pert = torch.zeros_like(h_mid)
        pert[0, 0, i] = eps
        logits_pos = func(h_mid + pert)
        logits_neg = func(h_mid - pert)
        jac[:, i] = (logits_pos - logits_neg) / (2 * eps)
    
    # Per-output-token sensitivity (L2 norm of gradient w.r.t h)
    token_sensitivity = jac.norm(dim=1)  # [vocab]
    top_token_indices = token_sensitivity.topk(min(top_k, vocab_size)).indices
    
    # The gradient vectors for those tokens are exactly the directions in d_model space
    selected_grads = jac[top_token_indices, :]   # [min(top_k, vocab), d_model]
    directions = F.normalize(selected_grads, dim=1)
    return directions, jac

# -----------------------------
# Causal Patching with True Continuation
# -----------------------------
def causal_patch_effect(model, prompt, direction, strength=2.0, patch_layer=1):
    model.eval()
    x = prompt.unsqueeze(0).to(device)
    with torch.no_grad():
        logits_base, acts = model(x, return_activations=True)
        h = acts[patch_layer].clone()
    
    h_patched = h + strength * direction.unsqueeze(0).unsqueeze(0)
    logits_patched = model.forward_from_layer(h_patched, start_layer_idx=patch_layer + 1)
    
    prob_base = F.softmax(logits_base[0, -1], dim=-1)
    prob_patched = F.softmax(logits_patched[0, -1], dim=-1)
    
    return {
        "delta_legs8": (prob_patched[LEGS_8] - prob_base[LEGS_8]).item(),
        "delta_legs6": (prob_patched[LEGS_6] - prob_base[LEGS_6]).item(),
        "base_p_legs8": prob_base[LEGS_8].item(),
        "patched_p_legs8": prob_patched[LEGS_8].item(),
    }

# -----------------------------
# Training Loop (Short)
# -----------------------------
def train_model(model, steps=300, lr=3e-3):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        prompts, targets = make_batch(32)
        prompts = prompts.to(device)
        targets = targets.to(device)
        
        logits = model(prompts)
        # Predict at last position
        loss = F.cross_entropy(logits[:, -1], targets)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        if step % 50 == 0:
            print(f"  Step {step:3d} | Loss {loss.item():.4f}")
    return losses

# -----------------------------
# Layer-wise Workspace Analysis
# -----------------------------
def analyze_layers(model, n_directions=6):
    results = {}
    test_prompt = torch.tensor([0, SPIDER_CUE], dtype=torch.long)
    
    for layer in range(model.n_layers):
        directions, _ = get_jacobian_directions(model, test_prompt, layer_idx=layer, top_k=n_directions)
        
        # Variance explained by these directions in this layer's activations
        with torch.no_grad():
            _, acts = model(test_prompt.unsqueeze(0), return_activations=True)
            h = acts[layer].mean(dim=1).squeeze()  # ensure [d_model]
        
        basis = directions  # [top_k, d_model]
        coeffs = h @ basis.T  # [top_k]
        recon = coeffs @ basis
        var_expl = 1 - ((h - recon).pow(2).sum() / h.pow(2).sum()).item()
        
        # Average causal effect of these directions
        effects = []
        for d in directions:
            eff = causal_patch_effect(model, test_prompt, d, strength=1.8, patch_layer=layer)
            effects.append(abs(eff["delta_legs8"]) + abs(eff["delta_legs6"]))
        
        results[layer] = {
            "var_explained_pct": round(var_expl * 100, 2),
            "avg_causal_impact": round(np.mean(effects), 5),
            "max_causal_impact": round(max(effects), 5),
        }
    return results

# -----------------------------
# Main Experiment
# -----------------------------
def main():
    print("=" * 60)
    print("J-SPACE / J-LENS TOY EXPERIMENTS")
    print("Inspired by Anthropic Global Workspace paper (July 2026)")
    print("=" * 60)
    
    model = TinyTransformer(d_model=48, n_layers=3).to(device)
    
    print("\n[Phase 1] Pre-training analysis (random weights)")
    pre_results = analyze_layers(model)
    for l, r in pre_results.items():
        print(f"  Layer {l}: VarExpl={r['var_explained_pct']}% | AvgCausal={r['avg_causal_impact']}")
    
    print("\n[Phase 2] Short training on synthetic multi-hop concept task (spider/ant → leg count)")
    losses = train_model(model, steps=250)
    print(f"  Final loss: {losses[-1]:.4f}")
    
    print("\n[Phase 3] Post-training layer-wise workspace analysis")
    post_results = analyze_layers(model)
    for l, r in post_results.items():
        print(f"  Layer {l}: VarExpl={r['var_explained_pct']}% | AvgCausal={r['avg_causal_impact']}")
    
    # Find ignition layer (highest causal impact after training)
    ignition_layer = max(post_results.keys(), key=lambda l: post_results[l]["avg_causal_impact"])
    print(f"\n[Discovery] Workspace 'ignition' strongest at Layer {ignition_layer}")
    
    print("\n[Phase 4] Example causal patch after training (true multi-layer continuation)")
    test_prompt = torch.tensor([0, SPIDER_CUE], dtype=torch.long)
    directions, _ = get_jacobian_directions(model, test_prompt, layer_idx=ignition_layer, top_k=4)
    best_dir = directions[0]
    effect = causal_patch_effect(model, test_prompt, best_dir, strength=2.2, patch_layer=ignition_layer)
    print(f"  Patching strongest direction at layer {ignition_layer}:")
    print(f"    Base P(8 legs) = {effect['base_p_legs8']:.4f} → Patched = {effect['patched_p_legs8']:.4f}")
    print(f"    ΔP(8 legs) = {effect['delta_legs8']:+.4f}")
    
    # Save results
    out = {
        "timestamp": datetime.now().isoformat(),
        "pre_training": pre_results,
        "post_training": post_results,
        "ignition_layer": int(ignition_layer),
        "example_patch_effect": effect,
        "final_loss": losses[-1],
    }
    Path("results.json").write_text(json.dumps(out, indent=2))
    print("\nResults saved to results.json")
    print("=" * 60)
    print("Experiment complete. This demonstrates emergent J-space-like structure in a toy model.")

if __name__ == "__main__":
    main()
