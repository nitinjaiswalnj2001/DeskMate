---
base_model: Qwen/Qwen3.5-4B
tags:
- visual-memory
- safetensors
---
# DeskMate two-tier adapter

Custom PyTorch recurrent visual adapter for Qwen/Qwen3.5-4B revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a. Requires the matching frozen vision and language stacks for real questions. This is neither a complete language model nor a PEFT LoRA checkpoint. No remote code execution is required. Review the Python files before importing.

Save these five files in an adapter/ directory. With torch and safetensors installed, from its parent directory run the following.

    python -B -c "from adapter import load; m=load(); print(m.reset(2048).bytes())"

Expected 2064496. Use one state per session. For each 144 by 2560 vision grid v, update s = m(s, m.compress(v)). For a pooled 2560-dimensional question embedding q, m.project(s,q) produces three grids for the decoder. See the companion GitHub source package for the fixed Qwen forward wrapper. Companion source: https://github.com/nitinjaiswalnj2001/DeskMate . Adapter weights: https://huggingface.co/nitinjaiswal/DeskMate-4B-Memory .

SHA-256 of adapter.safetensors is 648f519dc984a1fb312b2e5d450b64b786cb90f0dc7e542df728d3f05eddfd74. Includes PCA basis and mean and 203,912 trainable parameters. Trained for 48 steps on three [VideoCUA](https://huggingface.co/datasets/ServiceNow/VideoCUA) development recordings and constructed combinations. The [base](https://huggingface.co/Qwen/Qwen3.5-4B) remained frozen. Base license Apache-2.0, dataset card MIT. No separate open-source reuse license has been selected for the adapter.

Research only. Experiment 14 achieved 17/25 at 2 MiB. Fresh longer recordings yielded 5/9. Experiment 18 original and time-aware readers tied at 2/12 temporal. Stored features may expose sensitive information. Use synthetic or authorized fixtures only. Never rely on outputs for actions.
