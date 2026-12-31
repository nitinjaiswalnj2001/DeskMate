# DeskMate fixture-only runner

Replay a disappearing window through DeskDive's Guide Console and compare the answer from learned visual memory with the latest frame and a reset. The demo draws five synthetic frames locally. A blue panel turns red or green for one frame and returns to blue. Open the generated HTML report to see each frame and expand the three Console replies.

This Windows research build uses real local IPC and an offscreen terminal. It has no live desktop mode, agent actions, microphone or clipboard input. Choose the scene at launch with --scene red, --scene green or --scene both. The default mock checks delivery without a model. Choose external for a local vision provider with image history or gpu for the pinned internal adapter. [Clean checkout test notes](VERIFICATION.md).

## First run on Windows x64

Use PowerShell with Python 3.12, Git, tar, Rust and Cargo on PATH. Use a recent stable Rust toolchain with its matching C/C++ linker. Development used Rust GNU 1.101, MSYS2 UCRT64 GCC and Windows named pipes. With GNU, put the UCRT64 bin directory before Rust's bin directory on PATH if GCC fails to preprocess. Other platforms and toolchains are unverified.

~~~powershell
git clone https://github.com/nitinjaiswalnj2001/DeskMate.git
cd DeskMate
python -B deskmate.py mock
python -B test_fixture.py
Start-Process .\outputs\mock.html
~~~

The first run fetches the pinned upstream tag and locked Rust dependencies and compiles only the fixture executable. Allow several minutes and several GB of disk. No Python packages, GPU, credentials, models or datasets are needed for mock mode. Expected replies are fixed A for populated memory and latest, D after reset. These simulated choices have no accuracy meaning. Tests check the generated images, recording order and rendered text. The script exits after both scenes.

Run python -B build_console.py to rebuild after source changes. The ignored .work directory contains build products, the verified upstream archive and the fixture sandbox. Use a clean .work directory after an interrupted archive or tag verification failure. For offline builds set DESKMATE_UPSTREAM to a local Git checkout containing the exact v0.5.2 tag, provide Cargo's cached locked dependencies and set CARGO_NET_OFFLINE=true. Git must be able to fetch the tag from that checkout.

## Path 1 - external memory with a local vision provider

Start an existing local Ollama server. Select a locally installed vision model with multi-image support. The following example uses qwen3.5:4b. No automatic pull or API key is used.

~~~powershell
ollama list
python -B deskmate.py external --model qwen3.5:4b --scene red
Start-Process .\outputs\external.html
~~~

The client checks /api/show for vision capability. A synthetic blue panel primes the model before the Console timeout starts. It then keeps the last three distinct consecutive PNG states, including a return to blue. Stored image payload is capped at 2 MiB. Memory sends three images in order, latest sends one and reset sends none. Replies must be a single choice letter. A successful request does not guarantee that the model noticed the intervening color.

For another **local** OpenAI-compatible server supporting /v1/chat/completions with multiple image_url data URLs, replace the example identifier. Confirm support with --vision. This provider has a mocked protocol test only.

~~~powershell
python -B deskmate.py external --provider openai --port 1234 --model LOCAL_VISION_ID --vision
~~~

The launcher permits only HTTP on 127.0.0.1, without authentication or redirects. Select a local inference server that does not forward to the cloud. It does not modify upstream provider configuration. Other DeskDive adapters and hosted accounts are outside this fixture bridge. A server rejecting images, returning commentary or stalling may end the run. Check the model identifier, capability, port and available memory. The warm-up can take up to 90 seconds. Use mock mode to diagnose IPC independently.

## Path 2 - internal adapter on an NVIDIA GPU

Use the same shell from the repository root. The tested research stack used CUDA PyTorch 2.11.0+cu128 and an RTX 5050 Laptop GPU. Install the matching CUDA build before the remaining packages. Allow approximately 10 GB for the official model in addition to the build and Python environment. Use the public [adapter](https://huggingface.co/nitinjaiswal/DeskMate-4B-Memory) and the exact [base revision](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a).

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt huggingface_hub
.\.venv\Scripts\hf.exe download nitinjaiswal/DeskMate-4B-Memory adapter.safetensors --revision 2f2365dd43f531becd18538a6ddfc9d1604c541d --local-dir adapter
.\.venv\Scripts\python.exe -B smoke.py
.\.venv\Scripts\hf.exe download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --include "model*.safetensors" "model.safetensors.index.json" "config.json" "tokenizer.json" "preprocessor_config.json" "tokenizer_config.json" --local-dir model
.\.venv\Scripts\python.exe -B deskmate.py gpu --scene red
Start-Process .\outputs\gpu.html
~~~

With existing files, skip the downloads and set DESKMATE_ADAPTER_FILE to the adapter file and DESKMATE_MODEL_DIR to the directory containing the official config, tokenizer, index and shards. The adapter and both shards are SHA-256 checked. smoke.py runs a CPU tensor check for deterministic replay, sensitivity to a changed frame and logical reset. The standalone demo.py bypasses DeskDive for a direct GPU check. The custom inference runtime requires nvidia-smi and 5,000 MiB free at launch. Guards check memory and temperature between operations. Avoid simultaneous GPU jobs. Do not disable assertions. Inference is offline. The GPU script records timings and logits under outputs/ and local resource readings in hardware.jsonl. Existing reports for the chosen mode are replaced.

## What runs

1. [Python launcher](deskmate.py) generates PNGs, sends timestamped frames independently of chat and starts a loopback-only service. The session capability rotates on reset. It rejects stale keys, invalid frame hashes and duplicate or older timestamps.
2. [Rust fixture client](integration/console_demo.rs) uses the [pinned DeskDive patch](integration/console.patch), actual Console.send, a private Windows named pipe, daemon status and a restricted shell handler. The stock Ollama protocol client talks to this local service. A separate Ollama installation is unnecessary.
3. In GPU mode the [adapter](adapter/dual.py) receives frozen visual grids, updates two fast records and selectively consolidates changes into 14 slow records. Three question-conditioned projections enter the frozen Qwen decoder. The default mutable state is 2,064,496 bytes. Each answer uses a fresh decoder. A cleared state can still guess.
4. The Console reconnects and polls for the final streamed choice. The full Live tab renders into Ratatui TestBackend. The HTML report contains those captured text buffers. Default test status strings such as Mic on and No model bound describe simulated devices and routing. No real microphone is opened. No desktop shell commands or desktop tools are dispatched. The installed interactive app and live daemon remain untested.


## Prior pilot results

| Experiment | Observations |
|---|---|
| 14 | Five held-out recorded sessions, 25 choices at 2 MiB. Two-tier 17, slow-only 17, external events 16, latest 14, recent 13. Two-tier 18 at both 512 and 1024 KiB. |
| 15–17 | Same four constructed interruptions, memory 3/4, latest 0/4, reset 1/4. Only one of two complete pairs distinguished. Repeated diagnostics. |
| 17 | Two fresh sessions, 127 samples per active arm, memory 5/9, latest 4/9, reset 4/9. Memory missed both ordering questions. |
| 18 | Four synthetic opposite-direction histories. Original and time-aware readers each 6/16 overall and 2/12 temporal. Events and latest each 4/16 and 0/12 temporal. Exact witness diagnostic 5/16 and 1/12 temporal. Zero complete temporal pairs. The time-aware variant did not improve accuracy. |

Small correlated forced-choice pilots. The model can guess from wording and confuse historical and current state. No claim of robust recall or production readiness. The optional demo is a new illustrative fixture. Historical benchmark harnesses, raw data, and the time-aware variant are outside this release. The commands reproduce the packaged checks only. Experiment 17 used real local named-pipe IPC and a full in-memory Console with a fixture shell. Live interactive behavior remains unverified.

## Attribution and release checklist

[DeskDive v0.5.2](https://github.com/lymvista/DeskDive/tree/629a2292328dca6d7052e32d193662d581e40d87) supplied the prior integration environment. See licenses/ for upstream MIT, Apache and NOTICE files. The build fetches that dependency separately. The fixture patch adapts its IPC and Console interfaces. See also [third-party notices](licenses/THIRD_PARTY_LICENSES). [Official Qwen](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) is Apache-2.0. See licenses/Qwen-LICENSE. [VideoCUA](https://huggingface.co/datasets/ServiceNow/VideoCUA) declares MIT. Development used sessions 45792, 45833 and 53179 at revision 6ecc530df848f916bf0d195c66823ef8363abb93. No recordings included. Dependencies retain their own terms. Upstream notices do not grant a project-wide license. Upstream files retain their original licenses. No separate open-source license has been selected for the new DeskMate code or adapter yet. The adapter is publicly downloadable as a research preview without a separate open-source reuse license selected.

The source preview excludes weights, recordings, caches and private data. The separate Hugging Face model package contains the adapter files, model card and Qwen license notice.
