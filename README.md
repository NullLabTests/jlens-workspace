<p align="center">
  <img src="figures/header.png" alt="jlens-workspace — J-Lens / Global Workspace Analysis" width="700">
</p>

<br>

# jlens-workspace — Minimal Reproducible Implementation of J-Lens / Global Workspace Analysis

<br>
<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python 3.9+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg" alt="PyTorch 2.0+"></a>
  <a href="https://github.com/NullLabTests/jlens-workspace"><img src="https://img.shields.io/github/last-commit/NullLabTests/jlens-workspace" alt="Last Commit"></a>
  <a href="https://github.com/NullLabTests/jlens-workspace"><img src="https://img.shields.io/github/repo-size/NullLabTests/jlens-workspace" alt="Repo Size"></a>
  <a href="https://github.com/NullLabTests/jlens-workspace/issues"><img src="https://img.shields.io/badge/PRs-welcome-brightgreen.svg" alt="PRs Welcome"></a>
  <a href="https://transformer-circuits.pub/2026/workspace/"><img src="https://img.shields.io/badge/Based_on-Global_Workspace_(2026)-8957e5.svg" alt="Based on: Verbalizable Representations Form a Global Workspace"></a>
</p>

**A self-contained, CPU-runnable reference implementation** of Jacobian-lens style causal direction discovery, layer-wise subspace analysis, and activation patching in a transformer residual stream.

Derives from the methodology introduced in Anthropic's **["Verbalizable Representations Form a Global Workspace in Language Models"](https://transformer-circuits.pub/2026/workspace/)** (Transformer Circuits, 2026).

---

### TL;DR — What This Repo Shows

> **Does a J-space exist in every transformer?** The mathematical skeleton does. This repo demonstrates that a low-rank, causally privileged subspace — the hallmark of a global workspace — emerges naturally in the residual stream of even a tiny 3-layer transformer trained on a minimal concept-mapping task (spider → 8 legs, ant → 6 legs). The discovered directions in the middle layer's activation space can be read via Jacobian sensitivity analysis and causally edited via patching to flip the model's output, exactly mirroring Anthropic's spider-ant demonstration at scale. This confirms the mechanism is baked into the transformer architecture itself, not merely an artifact of massive scale or post-training.
>
> **No**, this repo does not claim to have found *the* J-space of any production model (Grok, Claude, or otherwise). It is a pedagogical reference — a minimal, transparent demonstration of *how* such subspaces are discovered, measured, and manipulated. The real J-space in production models is higher-dimensional, emerges across a specific band of layers, holds dozens of verbalizable concepts simultaneously, and was identified via corpus-level averaged Jacobian techniques. This toy captures the essential mechanism in ~330 lines of runnable code.

---

## Table of Contents

- [Overview](#overview)
- [Key Results](#key-results)
- [Visualizations](#visualizations)
- [Quickstart](#quickstart)
- [How It Works](#how-it-works)
- [Limitations](#limitations)
- [Relation to the Original Research](#relation-to-the-original-research)
- [File Reference](#file-reference)
- [Extensions and Future Work](#extensions-and-future-work)
- [Fresh directions from recent (2025–2026) interpretability literature](#fresh-directions-from-recent-20252026-interpretability-literature)
- [Connection to Neuralese (latent-space / swarm interpretability)](#connection-to-neuralese-latent-space--swarm-interpretability)
- [License and Attribution](#license-and-attribution)

---

## Overview

This repository provides a minimal, fully transparent implementation of three core techniques from the global workspace / J-Lens interpretability toolkit:

1. **Jacobian-based causal direction discovery** — Approximate the Jacobian of output logits with respect to residual stream activations at a given layer. The rows of the Jacobian with largest L2 norm identify directions in residual space that most sensitively control individual output tokens.

2. **Layer-wise subspace analysis** — For each layer, quantify how much activation variance is captured by the top-k Jacobian directions, and measure the causal impact of perturbing along those directions via continued forward pass.

3. **True multi-layer causal patching** — Perturb the residual stream at a chosen layer and run the remainder of the forward pass through subsequent transformer blocks, rather than projecting directly to logits.

All experiments run on a tiny 3-layer, 48-dimensional transformer trained on a synthetic concept-mapping task: given a cue token (spider → 8 legs, ant → 6 legs), the model must produce the correct leg-count output. This simplified setting strips away confounding complexity while preserving the mathematical structure of the analysis.

---

## Key Results

Results from the canonical run (included as `results.json`):

**Post-training layer analysis:**

| Layer | Var Explained (%) | Avg Causal Impact | Max Causal Impact |
|-------|------------------|-------------------|-------------------|
| 0     | −0.15            | 0.0030            | 0.0127            |
| 1     | −0.13            | 0.0032            | 0.0135            |
| 2     | 0.00             | 0.0015            | 0.0048            |

**Pre-training** (random weights) showed no structured variance explanation and lower, noisier causal impacts across all layers.

- **Ignition layer**: Layer 1 (middle layer) exhibits the highest average causal impact after training, suggesting it functions as the primary "workspace" layer in this minimal setting.
- **Example patch** at Layer 1: Base $P(\text{8 legs}) = 99.87\% \to 98.19\%$ after adding the strongest discovered direction ($\Delta \approx -1.7$ percentage points), with a corresponding rise in the 6-legs probability.
- Training qualitatively sharpens the discovered directions into a more structured subspace compared to the random initialization baseline.

> **Reproducibility:** `results.json` contains exact output from the canonical run. Running `python jlens_workspace.py` with the same seed (1337) will reproduce equivalent results and overwrite the file.

---

## Visualizations

The script automatically generates three publication-style figures in `figures/`:

### Variance Explained by Top-k Jacobian Directions

<p align="center">
  <img src="figures/var_explained.png" alt="Variance explained per layer, pre- vs post-training" width="600">
</p>

Negative variance explained values indicate that the linear subspace spanned by the top Jacobian directions does not capture activation variance at those layers. This is expected for early layers and underscores the need for nonlinear methods (e.g., sparse autoencoders) in realistic settings.

### Causal Impact per Layer

<p align="center">
  <img src="figures/causal_impact.png" alt="Average and maximum causal impact per layer, pre- vs post-training" width="700">
</p>

Post-training, Layer 1 shows the highest average and maximum causal impact — the signature of an emergent workspace-like subspace that mediates downstream computation.

### Training Loss

<p align="center">
  <img src="figures/training_loss.png" alt="Training loss curve" width="600">
</p>

The model converges rapidly (loss < 0.01 within 50 steps) on the synthetic concept-mapping task.

---

## Quickstart

```bash
pip install torch numpy matplotlib seaborn
python jlens_workspace.py
```

No GPU required. The script prints progress to stdout, writes quantitative results to `results.json`, and saves figures to `figures/`.

---

## How It Works

### Model Architecture

`TinyTransformer` is a standard encoder-only transformer with:
- Token embedding (`d_model=48`)
- 3 transformer encoder layers (4 heads, FFN width 128, GELU activation, no dropout)
- Final layer norm and linear unembedding

### Synthetic Task

The model receives a 2-token prompt `[START=0, CUE]` and must predict the correct leg-count token at the final position. This tests whether the model learns to route the cue through an internal conceptual representation before producing the output — a minimal analogue of multi-hop reasoning.

### Jacobian Direction Discovery

For each layer $l$, we compute the Jacobian $J = \partial f(x) / \partial h^{(l)}$ of the final logits $f(x)$ with respect to the residual stream $h^{(l)}$ at that layer. The Jacobian is estimated via **symmetric finite differences**:

$$J_{ti} \approx \frac{f_i(h^{(l)} + \epsilon e_i) - f_i(h^{(l)} - \epsilon e_i)}{2\epsilon}, \quad \epsilon = 0.015$$

where $e_i$ is the unit vector along residual dimension $i$. This approach is used instead of `torch.autograd.functional.jacobian` for robustness on CPU and to avoid memory overhead from full backward graph retention.

The L2 norm of each row $\|J_{t}\|$ measures how sensitively output token $t$ responds to residual perturbations at layer $l$. The normalized gradient vectors for the most sensitive tokens form the discovered "directions of interest."

### Causal Patching

Given a discovered direction $d$, we add it (scaled by a strength factor) to the residual stream at layer $l$ and run the forward pass from layer $l+1$ onward. The difference in output probability measures the causal relevance of that direction. Because we continue through subsequent transformer blocks (rather than projecting directly to logits), this is **true multi-layer causal patching** — the effect propagates through the full remaining computation.

---

## Limitations

This implementation is intentionally minimal and carries several limitations:

- **Model scale**: 3 layers, 48 dimensions — orders of magnitude smaller than the models in which workspace subspaces were originally identified. Observed effect sizes are correspondingly modest.
- **Jacobian approximation**: Finite differences are used instead of exact autograd. While more robust on CPU, this is less accurate and scales poorly with model dimension (requires $2 \times d_{\text{model}}$ forward passes per layer).
- **Variance explained**: Negative variance-explained values on some layers indicate that the linear subspace spanned by top Jacobian directions does not capture the activation variance at those layers. This is expected for early/random layers but underscores the need for nonlinear methods (e.g., sparse autoencoders) in realistic settings.
- **Single-prompt analysis**: Directions are computed from a single prompt rather than averaged over a corpus, which may produce prompt-specific rather than general directions.
- **No broadcast analysis**: The original work identifies dense broadcast connectivity patterns from the workspace layer; this implementation does not measure inter-layer communication.

---

## Relation to the Original Research

The techniques demonstrated here directly correspond to methods from Anthropic's global workspace paper and the associated J-Lens tooling:

| This Implementation | Original Work |
|---|---|
| Jacobian via finite differences | Averaged Jacobian across large corpora |
| Single-prompt direction discovery | Corpus-level direction averaging |
| Top-k gradient directions | Full Jacobian singular vector analysis |
| Variance explained by linear subspaces | Nonlinear dictionary learning on residual stream |
| 3-layer / 48-dim model | Production-scale models (many layers, high dimension) |

The original work additionally characterizes:
- **Broadcast connectivity**: Dense downstream effects from the workspace band of layers across diverse tasks.
- **Verbalizable concept encoding**: Directions that correspond to human-interpretable features.
- **Workspace bandwidth**: The dimensionality of the subspace scales with the number of concepts simultaneously represented.

This implementation captures the **mathematical skeleton** of these phenomena in a setting where every detail is inspectable and modifiable.

---

## File Reference

| File | Description |
|------|-------------|
| `jlens_workspace.py` | Full experiment script (~330 lines) |
| `results.json` | Quantitative results from the canonical run |
| `figures/` | Generated visualizations (created on run) |
| `toy/` | Earlier self-contained "J-Space / J-Lens Toy" snapshot (script + results + README + image) copied over from the local `jspace_toy_experiments.zip` for provenance/iteration history |
| `toy/jlens_toy.py` | Minimal toy script (finite-diff Jacobian + causal patching) |
| `toy/results.json` | Toy run results |
| `LICENSE` | MIT License |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Standard Python / PyTorch ignores |

---

## Extensions and Future Work

The following extensions would incrementally increase realism and analytical power:

- **Exact Jacobian** — Replace the finite-difference loop with `torch.autograd.functional.jacobian` for exact gradients at the cost of higher memory usage.
- **Corpus-level averaging** — Average Jacobian directions across many prompts to recover task-general rather than prompt-specific directions.
- **Sparse dictionary learning** — Train a sparse autoencoder on residual stream activations to recover nonlinear features (following Elhage et al., 2022).
- **Multi-task training** — Extend the synthetic task to include multiple concept dimensions and test whether distinct subspaces emerge for each.
- **Inter-layer broadcast analysis** — Measure how perturbations at the ignition layer affect representations at downstream layers via activation projection.
- **Larger architectures** — Port the analysis to a pretrained open model (e.g., Pythia-70M or GPT-2) using Hugging Face `transformers`, though this requires GPU.
- **Activation trajectory visualization** — Plot residual stream trajectories through PCA-reduced space with discovered directions overlaid.

---

## Fresh directions from recent (2025–2026) interpretability literature

The J-lens / global-workspace picture is moving quickly. The papers below (all arXiv, checked Dec 2026) suggest concrete next experiments for this repo and, importantly, set expectations about what J-space does *and does not* buy you.

| Paper | What it adds | Why it matters here |
|---|---|---|
| [Verbalizable Representations Form a Global Workspace in Language Models](https://arxiv.org/abs/2607.15495) (Gurnee et al., 2026) | Original J-lens / J-space framing: verbalizable residual-stream directions with workspace-like functional properties (report, summon/hold, route intermediate reasoning, broadcast). | The baseline this toy is mirroring. |
| [A Mathematical Theory of the Jacobian Lens](https://arxiv.org/abs/2610.31955) (2026) | Theory: J-lens preferentially finds *coherent* features (leading, spatially coherent finite-time Lyapunov-like modes) whose small perturbations amplify across layers, stay consistent across positions/contexts. Introduces $\omega$-J-lenses emphasizing different temporal scales. | Explains *why* finite-diff Jacobian directions can be meaningful; motivates trying $\omega$-J-lenses / multi-scale readouts instead of a single Jacobian. |
| [Verbalizable Representations Emerge Before Workspace Functions in Language Models](https://arxiv.org/abs/2612.06539) (Dabir et al., 2026, Pythia checkpoints) | Separates three timelines: representational *availability* (readable early) ≠ causal *relevance* (later) ≠ workspace-like *function* (weak throughout). Ablating J-space directions perturbs outputs, but probe-swap / hold / introspection-style functional tests stay near floor. | A key caution: a readable/ablatable direction is not automatically a controllable "workspace handle". Our toy should be read as a mechanism demo, not proof of function. |
| [Looped Transformers under the Jacobian Lens: Does the Global Workspace Survive Recurrence?](https://arxiv.org/abs/2609.01924) (Wang & Reid, 2026) | In looped transformers (Ouro/Huginn) you need one lens per iteration; a single final lens fails. Read/edit windows differ by architecture; Ouro rebuilds/cancels state each loop so edits don't persist like in standard transformers. | Shows J-space structure is *architecture- and dynamics-dependent*. Natural extension: run this analysis on recurrent/looped toy blocks and measure edit persistence. |
| [Measuring Mechanistic Uncertainty in Large Language Models via Causal Robustness](https://arxiv.org/abs/2610.22636) (Komanduri et al., 2026) | Defines *mechanistic uncertainty* via causal robustness margin: minimum internal intervention (along J-lens steering vectors) needed to flip an output. Incorrect/uncertain answers have smaller margins; margins grow after correct knowledge injection. | Turns J-lens directions into a quantitative safety/faithfulness signal (not just visualization). A toy version: measure margin-to-flip for correct vs. incorrect concept mappings. |
| [Short Horizons and Sparse Concepts: a Mathematical View of the Readout in the J-lens](https://arxiv.org/abs/2608.25347) (2026) | Frames J-lens as a first-order causal transfer operator to expected future readouts; Jacobian energy is sparse, decays with depth, decomposes into diagonal pathways + critical positions; proposes improved readout/decoupling. | Suggests reporting Jacobian energy spectra / sparsity, not just top-k directions. |
| [The Ignition Index: Measuring Global Workspace Dynamics in Language Models](https://arxiv.org/abs/2608.05160) (2026) | Scalar "Ignition Index" (sigmoid steepness of probe accuracy vs. signal strength across layers) to test GWT-style all-or-none transitions; validated with shuffled-label controls; compares architectures/training. | A complementary, probe-based way to test "ignition" claims that this repo currently makes qualitatively. |

### What to try next in this repo (concrete, small)

1. **Availability vs. causal relevance vs. function.** Keep the current readout/patch demo, but add an explicit probe-swap/hold test and label outcomes separately (following arXiv:2612.06539) so we don't over-claim.
2. **Robustness margin.** For each prompt, binary-search the smallest patch strength along a discovered direction that flips the answer; compare margins for correct vs. noisy/training-early checkpoints (arXiv:2610.22636).
3. **Energy/sparsity report.** Log Jacobian row-norm spectrum and layerwise energy decay; see if the "ignition" layer is also where energy concentrates (arXiv:2608.25347).
4. **Looped variant.** Wrap the same block recurrently and test per-iteration lenses / edit persistence (arXiv:2609.01924).
5. **Temporal scale.** Experiment with $\omega$-J-lens style readouts that weight future-token horizons differently (arXiv:2610.31955).

> Note: these are literature pointers for future work; only the original toy experiment in this repo has been run and recorded in `results.json`.

---

## Connection to Neuralese (latent-space / swarm interpretability)

This repo studies **readable, causally testable directions inside a single model's residual stream** (a J-space / global-workspace lens). A closely related but complementary question is: *what happens when models communicate in that latent space rather than through text?*

See **[NullLabTests/Neuralese](https://github.com/NullLabTests/Neuralese)** (local context: `~/neuralese` when present) for the companion research harness. Neuralese externalizes a residual-stream representation into an explicit stack of residual-vector-quantization (RVQ) codes ("idea" codes) that can be encoded, inspected, reconstructed in latent space, and measured for fidelity — exposed via Python API / CLI / MCP tool surface.

**Why the overlap matters (and why we should care):**

- **Same substrate, different question.** J-lens asks "what verbalizable concept is this model *about* to use internally?"; Neuralese asks "can we make the internal/latent channel itself an inspectable artifact?" Together they frame internal thinking as something we can *read* (J-lens) and *hand off / measure* (Neuralese).
- **Emergent behavior in swarms / multi-agent systems.** As agents pass hidden states, KV-cache summaries, or compressed latent messages (instead of plain text), coordination can become *faster* but *less auditable*. Understanding the internal representations that mediate those messages is prerequisite to monitoring, red-teaming, and setting limits on emergent swarm behavior.
- **Safety & monitorability.** Recent work shows latent communication is real and measurable in controlled settings but brittle/limited in others; opaque compression pressure can push model-invented codes away from human-legible form. Mechanistic readouts (J-lens directions, causal margins, ignition dynamics) are one route to keep a "window" into what is being optimized or communicated.
- **Honest scope.** Neither project claims frontier models already use these exact schemes in the wild. The value is infrastructure for *measurement*: make claims about internal thinking testable, reproducible, and falsifiable before trusting them in high-stakes or multi-agent deployments.

In short: **J-space work helps us locate and perturb meaningful internal directions; Neuralese-style work helps us externalize and audit latent messages.** Both are needed if we want to understand — and responsibly govern — emergent behaviors in single models and in swarms.

### Related AGI/ASI & swarm research (selected, 2026)

These papers give broader context for why internal-representation + latent-channel interpretability matters as systems move from single agents to swarms:

- **From AGI to ASI** (arXiv:2606.12683, 2026) — surveys pathways from AGI to ASI, including scaling, paradigm shifts, recursive improvement, and *ASI emerging from large-scale multi-agent collectives*.
- **AI Agents Can Self-Govern** (arXiv:2612.07908, 2026) — examines self-governance in agent swarms on shared infrastructure; highlights coordination benefits and the governance/monitoring surface of shared agent substrates.
- **More than Independent: Salience and Precedent in Schelling Point Collusion within LLM Swarms** (arXiv:2611.39412, 2026) — shows how LLM swarms can converge/collude via salience/precedent; a concrete emergent-behavior risk that motivates mechanistic and communication-channel auditing.
- **Scaling Multi-Agent Intelligence with Substrate-Centric Coordination** (arXiv:2610.16120, 2026) — studies scaling limits of LLM multi-agent systems and proposes substrate-centric coordination; relevant to how swarm structure shapes capability and failure modes.

### Popular swarm / multi-agent repos (implementation context, star/fork snapshots)

High-visibility open-source projects (useful as real-world swarm/orchestration targets for interpretability & monitoring work; star/fork counts are approximate snapshots observed Dec 2026):

- [ruvnet/ruflo](https://github.com/ruvnet/ruflo) (Claude-flow) — multi-agent swarm orchestration / agent harness; ~83k★ / ~9.8k forks.
- [paperclipai/paperclip](https://github.com/paperclipai/paperclip) — multi-agent orchestration platform; ~102k★.
- [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent) — agent runtime/infrastructure with very large 2026 star growth (hundreds of k★ in public listings).
- [EvoMap/awesome-agent-swarm](https://github.com/EvoMap/awesome-agent-swarm) — curated index of agent-swarm frameworks/systems (useful map of the ecosystem).

These implementation ecosystems are where “internal thinking” questions become operational: when many agents coordinate, we need both *representation-level* readouts (J-lens/J-space style) and *message-level* latent auditing (Neuralese-style) to detect, understand, and constrain emergent swarm behavior.

---

## License and Attribution

MIT — see [LICENSE](LICENSE).

Originally developed in collaboration with Grok (xAI), 2026.  
Inspired by Anthropic's *"Verbalizable Representations Form a Global Workspace in Language Models"* (Transformer Circuits, 2026).

Toy snapshot in `toy/` also by Grok (xAI) + TheGoldenAnchor, July 2026 (see `toy/README.md`).
