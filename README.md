# DeskMate

Independent research prototype for read-only visual working memory, inspired by Skydive and built through experiments with DeskDive. This is an initial source preview; the full desktop integration is not included. Frozen Qwen3.5-4B visual grids enter two fast recurrent slots. Learned gates consolidate pre-change features into 14 slow slots at the default 2 MiB ceiling. Three question-conditioned reads feed continuous embeddings to the frozen decoder. The adapter stores 2,064,496 mutable bytes, including strengths and ages. Reset by discarding the state and calling m.reset(2048). No ordinary decoder cache persists. This is experimental and supplies no action authority or secure erasure guarantee.

## Offline quick start

Use Python 3.12 and a local PyTorch and safetensors installation. Run from this directory. The local export already contains the weights. Git excludes them. The trained 5.4 MB adapter and model card are available at [Hugging Face: DeskMate-4B-Memory](https://huggingface.co/nitinjaiswal/DeskMate-4B-Memory). After checkout, download the pinned adapter into adapter/ before running either demo.

    hf download nitinjaiswal/DeskMate-4B-Memory adapter.safetensors --revision 2f2365dd43f531becd18538a6ddfc9d1604c541d --local-dir adapter
    python -B smoke.py

The CPU check uses artificial feature tensors and verifies the checksum, strict state loading, reproducibility, sensitivity to a changed middle frame and logical reset. It passed on the export host. It measures mechanism behavior only.

## Optional GPU fixture

Use a dedicated environment with the CUDA build of torch matching the host, then install the other dependencies in requirements.txt. The research environment used Windows, CUDA 12.8, torch 2.11.0+cu128 and an RTX 5050 Laptop GPU. Install the Hugging Face CLI separately if needed. The following optional command downloads the large official base independently. Skip it if that revision already exists locally and supply the same files under model/ instead.

    hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --include "model*.safetensors" "model.safetensors.index.json" "config.json" "tokenizer.json" "preprocessor_config.json" "tokenizer_config.json" --local-dir model
    python -B demo.py

The optional script generates colored cards in RAM, scores memory and latest with four choices, and writes local hardware counters. It requires nvidia-smi and at least 5000 MiB free GPU memory. The custom loader checks both shard hashes. Run without Python optimization. This packaged GPU path and clean installation remain untested. No camera, desktop capture, clipboard, microphone, input control or desktop application is required.

## Prior pilot results

| Experiment | Observations |
|---|---|
| 14 | Five held-out recorded sessions, 25 choices at 2 MiB. Two-tier 17, slow-only 17, external events 16, latest 14, recent 13. Two-tier 18 at both 512 and 1024 KiB. |
| 15–17 | Same four constructed interruptions, memory 3/4, latest 0/4, reset 1/4. Only one of two complete pairs distinguished. Repeated diagnostics. |
| 17 | Two fresh sessions, 127 samples per active arm, memory 5/9, latest 4/9, reset 4/9. Memory missed both ordering questions. |
| 18 | Four synthetic opposite-direction histories. Original and time-aware readers each 6/16 overall and 2/12 temporal. Events and latest each 4/16 and 0/12 temporal. Exact witness diagnostic 5/16 and 1/12 temporal. Zero complete temporal pairs. The time-aware variant did not improve accuracy. |

Small correlated forced-choice pilots. The model can guess from wording and confuse historical and current state. No claim of robust recall or production readiness. The optional demo is a new illustrative fixture. Historical benchmark harnesses, raw data, the time-aware variant and DeskDive development patches are outside this minimal export. The commands reproduce the packaged checks only. Experiment 17 used real local named-pipe IPC and a full in-memory Console with a fixture shell. Live interactive behavior remains unverified.

## Attribution and release checklist

[DeskDive v0.5.2](https://github.com/lymvista/DeskDive/tree/629a2292328dca6d7052e32d193662d581e40d87) supplied the prior integration environment. See licenses/ for upstream MIT, Apache and NOTICE files. No DeskDive distribution is included. [Official Qwen](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) is Apache-2.0. See licenses/Qwen-LICENSE. [VideoCUA](https://huggingface.co/datasets/ServiceNow/VideoCUA) declares MIT. Development used sessions 45792, 45833 and 53179 at revision 6ecc530df848f916bf0d195c66823ef8363abb93. No recordings included. Dependencies retain their own terms. Upstream notices do not grant a project-wide license. Upstream files retain their original licenses. No separate open-source license has been selected for the new DeskMate code or adapter yet. The adapter is publicly downloadable as a research preview without a separate open-source reuse license selected.

The source preview excludes weights, recordings, caches and private data. The separate Hugging Face model package contains the adapter files, model card and Qwen license notice.
