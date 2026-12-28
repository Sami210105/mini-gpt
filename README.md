<p align="center">
  <img src="assets/readme/banner.svg" width="100%" alt="mini-GPT — a decoder-only Transformer built layer by layer">
</p>

<h1 align="center">mini-GPT</h1>

<p align="center">
  <strong>A GPT-style language model, built layer by layer.</strong><br>
  A 2.69M-parameter decoder-only Transformer in PyTorch, trained to generate character-level Shakespearean text.
</p>

<p align="center">
  <a href="https://github.com/Sami210105/mini-gpt/blob/main/generate.py"><img src="assets/readme/badge-python.svg" height="30" alt="Python"></a>
  <a href="https://github.com/Sami210105/mini-gpt/blob/main/mini_gpt.py"><img src="assets/readme/badge-pytorch.svg" height="30" alt="PyTorch"></a>
  <a href="https://github.com/Sami210105/mini-gpt/blob/main/transformer_block.py"><img src="assets/readme/badge-transformer.svg" height="30" alt="Decoder-only Transformer"></a>
  <a href="https://github.com/Sami210105/mini-gpt/blob/main/train.py"><img src="assets/readme/badge-parameters.svg" height="30" alt="2.69 million parameters"></a>
</p>

<p align="center">
  <a href="#architecture">Architecture</a> ·
  <a href="#project-structure">Project structure</a> ·
  <a href="#model-config-as-trained">Model config</a> ·
  <a href="#training">Training</a>
</p>

<p align="center">
  <img src="assets/demo.gif" width="900" alt="Mini-GPT loads the trained checkpoint, accepts the ROMEO prompt, and generates Shakespearean text in the terminal.">
</p>

<p align="center"><sub>Actual CPU inference using the supplied checkpoint. Tensor-shape logs omitted; timing edited for brevity.</sub></p>

<img src="assets/readme/divider.svg" width="100%" alt="">

## Architecture<img src="assets/readme/accent.svg" width="33" height="24" alt="">

<img src="assets/readme/architecture.svg" width="100%" alt="Character token IDs flow through embeddings, sinusoidal positional encoding, six decoder blocks, final LayerNorm and an LM head. Each block contains causal multi-head attention, a feedforward network and two residual Add and Norm steps.">

<details>
<summary>Original architecture reference</summary>

<p align="center">
  <img width="700" alt="Original transformer architecture reference" src="https://github.com/user-attachments/assets/e3f3dc39-af47-4859-b35c-db093ec999f8" />
</p>

</details>

Standard decoder-only (GPT-style) transformer:

```
tokens → embedding → + positional encoding → [transformer block] × N → LayerNorm → linear → logits
```

Each transformer block:
```
x → multi-head self-attention (causal) → Add & Norm → feedforward → Add & Norm
```

<img src="assets/readme/divider.svg" width="100%" alt="">

## Project structure<img src="assets/readme/accent.svg" width="33" height="24" alt="">

Built incrementally, one component at a time:

| File | Component |
|---|---|
| `self_attention.py` | Single-head scaled dot-product self-attention, built from raw matrix ops |
| `multihead_attention.py` | Multi-head attention with a `causal` toggle (masked/unmasked reusable) |
| `positional_encoding.py` | Sinusoidal positional encoding |
| `ffn_addnorm.py` | Position-wise feedforward network + residual Add & Norm |
| `transformer_block.py` | Full transformer block (attention + FFN + both Add & Norms) |
| `mini_gpt.py` | Full model: embedding → N stacked blocks → final norm → LM head, plus autoregressive `generate()` |
| `data.py` | Character-level tokenizer and batcher (`CharDataset`) |
| `train.py` | Training loop |
| `generate.py` | Load a checkpoint and sample text from a prompt |

A notable design choice: `MultiHeadAttention` takes a `causal` flag rather than hardcoding masking, so the same module could be reused for an encoder later.

<img src="assets/readme/divider.svg" width="100%" alt="">

## Dataset<img src="assets/readme/accent.svg" width="33" height="24" alt="">

Character-level tokenization on the [tiny Shakespeare](https://github.com/karpathy/char-rnn) corpus — no tokenizer library, ~65-character vocabulary, easy to reason about end-to-end.

<img src="assets/readme/divider.svg" width="100%" alt="">

## Model config (as trained)<img src="assets/readme/accent.svg" width="33" height="24" alt="">

| Hyperparameter | Value |
|---|---|
| `block_size` (context window) | 128 |
| `d_model` | 192 |
| `n_heads` | 6 |
| `d_ff` | 768 (4 × d_model) |
| `n_layers` | 6 |
| `batch_size` | 64 |
| `max_iters` | 3000 |
| `learning_rate` | 3e-4 |
| Parameters | 2,694,593 |

<img src="assets/readme/divider.svg" width="100%" alt="">

## Training<img src="assets/readme/accent.svg" width="33" height="24" alt="">

<img width="400" height="auto" alt="Original training screenshot" src="https://github.com/user-attachments/assets/6a490291-0e96-44d4-b18a-20e352c39faa" />

<img src="assets/readme/divider.svg" width="100%" alt="">

<p align="center">
  <img src="assets/readme/accent.svg" width="33" height="24" alt=""><br>
  <strong>Built layer by layer by <a href="https://github.com/Sami210105">Sami210105</a>.</strong>
</p>
