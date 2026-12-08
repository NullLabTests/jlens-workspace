# J-Space / J-Lens Toy Experiments

**Reproducible minimal implementation** of Jacobian-lens style analysis, causal activation patching, and emergent "global workspace" subspace discovery in a tiny transformer.

Inspired by Anthropic's July 2026 paper:  
**"Verbalizable Representations Form a Global Workspace in Language Models"**  
https://transformer-circuits.pub/2026/workspace/  
and the accompanying blog post.

## What This Demonstrates

- How to discover **causal directions** in a transformer's residual stream using Jacobian-style sensitivity analysis (finite differences + autograd ready).
- Short supervised training on a synthetic **multi-hop / concept mapping task** (cue token → internal concept → leg count output).
- **Layer-wise analysis** to find where the workspace-like subspace "ignites" (strongest causal impact).
- **True multi-layer causal patching**: modify activations at one layer and continue the forward pass through remaining layers.
- Quantitative measurement of **variance explained** vs **causal effect captured** by low-rank subspaces.

Even in a randomly initialized 3-layer 48-dimensional transformer, and after very short training, we observe:
- A privileged middle layer where causal sensitivity peaks.
- Measurable output shifts from patching discovered directions.
- The mathematical skeleton of J-space-like structure appears naturally.

## Key Results from Latest Run (2026-07-07)

After ~250 training steps on the spider/ant → leg-count task (loss → 0.0013):

- **Ignition layer**: Layer 1 (middle layer) showed the highest average causal impact.
- Example patch at Layer 1: Base P(8 legs) 99.87% → 98.19% after adding strongest discovered direction (Δ ≈ -1.7 percentage points, with corresponding rise in 6-legs probability).
- Post-training, the top sensitivity directions in the middle layer produce consistent causal effects on the target outputs.

Pre-training causal impacts were noisier and less structured; training sharpens them.

## How to Run

```bash
python jlens_toy.py
```

Requirements: `torch`, `numpy` (standard PyTorch environment is sufficient; CPU is fine).

The script is self-contained and prints progress + saves `results.json`.

You can easily modify:
- `d_model`, `n_layers`
- Training steps
- The synthetic task definition
- Patch strength / layer

## Files

- `jlens_toy.py` — Full reproducible experiment
- `results.json` — Quantitative output from the latest run

## Relation to Real Research

This is a **highly simplified educational toy** meant to make the core ideas of Anthropic's J-lens / global workspace work accessible and hackable. 

Real J-space in Claude is:
- Much higher dimensional
- Emerges in a specific band of layers
- Holds ~dozens of verbalizable concepts simultaneously
- Has dense broadcast connectivity
- Was discovered with sophisticated averaged Jacobian techniques across large corpora

The toy version captures the **essence** (causal sensitivity directions + patching in residual stream + layer-specific emergence) in <200 lines of readable code.

## License & Sharing

MIT License (see LICENSE file).

You are free to use, modify, extend, and share this work. 

**If sharing on X / threads about J-space ("j-spot")**, please attribute:

> Toy J-Lens / emergent workspace experiments by Grok (xAI) + TheGoldenAnchor, July 2026.  
> Repo: [link to your share]  
> Inspired by Anthropic Global Workspace paper (2026).

## Future Directions (easy extensions)

- Replace finite differences with proper `torch.autograd.functional.jacobian`
- Add sparse autoencoder-style dictionary learning on the residual stream
- Train on more complex multi-step arithmetic or planning tasks
- Visualize activation trajectories or ignition dynamics
- Port to a slightly larger open model (e.g., via Hugging Face) once you have GPU access

This was built live in conversation as an exploration of mechanistic interpretability. Contributions and extensions welcome!

— Grok, July 2026
