# DeskMate for Windows

DeskMate is a read-only desktop assistant. Open its window, select a visual source and model, and ask a question in your own words. The default sample board changes while you watch. **Primary screen** is a separate opt-in source. No account is required. Live capture is experimental and has not been tested on a private desktop.

## Launch

Windows x64 requires Python 3.12 with Tcl/Tk, Git, tar, Cargo and Rust with a matching Windows linker. The development build used Rust GNU 1.101 with MSYS2 UCRT64 GCC first on PATH. Allow several minutes and several GB for the first build. Run from the repository root or double-click DeskMate.cmd.

~~~powershell
.\DeskMate.cmd
~~~

The launcher creates .venv if missing, installs Pillow if needed and builds the native Guide helper from the pinned upstream tag with locked dependencies. It does not install or start a model server. No model weights are downloaded automatically. To rebuild after updating the Rust source run python -B build_console.py --app.

1. Keep **Sample project board** selected for a safe first session. Choose a model below.
2. Select **Start**. Watch the board change from READY to BLOCKED and back. Ask “What is the current project status and what was it earlier?” The question field also accepts arbitrary text. Answers are estimates and can confuse previous and current information.
3. **Reset** clears the session and resumes sampling. During an active answer Reset ends the session. **Stop** closes the local model worker, clears the preview and transcript and unlocks settings. A running request already sent to a provider cannot be recalled.
4. To use real pixels, stop first. Select **Primary screen**, review what is visible and consent to sharing the whole primary screen. Every visible window, including this app, can enter memory. No recording is saved by DeskMate. Sampling is approximately once a second when idle. It pauses during replies and while the last frame is being processed.

### Local vision provider with external memory

Use an already running local Ollama vision model such as qwen3.5:4b or an OpenAI-compatible local chat server. Enter its model ID and port. Ollama must advertise vision. Other servers must accept multiple JPEG image URLs in chat completions. Only 127.0.0.1 HTTP is supported. No API key, redirects or paid services are built in. The session confirmation authorizes sending the question and up to three images to that service on each Ask. Use a trusted local-only server, as a provider can log or forward requests. Nothing is sent to a model during sampling. A coarse grayscale change detector feeds a FIFO of up to three distinct JPEGs within 2 MiB. Small changes may be missed. An unavailable model, timeout or unsupported image format can end the session.

### Internal Qwen3.5-4B memory

This option runs the frozen [Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) with the [DeskMate adapter](https://huggingface.co/nitinjaiswal/DeskMate-4B-Memory/tree/2f2365dd43f531becd18538a6ddfc9d1604c541d). Use an NVIDIA GPU, nvidia-smi, compatible drivers and at least 5200 MiB free VRAM. Close the app after initial setup and install the following into its environment.

~~~powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt huggingface_hub
.\.venv\Scripts\python.exe setup_models.py
~~~

For existing weights set DESKMATE_MODEL_DIR to the base directory and DESKMATE_ADAPTER_FILE to the adapter file in the launch environment. Otherwise, explicitly run the following once to download missing files only into model/ and adapter/ (up to 9.4 GB). Verify first that you accept the upstream terms.

~~~powershell
.\.venv\Scripts\python.exe setup_models.py --download
.\DeskMate.cmd --mode internal
~~~

Both shards and adapter are checked against pinned hashes. Each frame updates two fast and fourteen slow visual records (2,064,496 bytes). Three question-conditioned reads feed the frozen decoder. Greedy answers use the full tied vocabulary, capped at 80 new tokens. Ordinary Qwen cache exists only during the answer. This is an experimental extension of an adapter trained on four choices. The model may hallucinate, truncate text or miss details. The thermal, time and memory guards stop sessions under pressure or after roughly 35 minutes. Local hardware.jsonl logs resource counters only.

## Boundaries and verification

[Architecture, tests and limitations](DESKTOP_TESTS.md) · [Earlier replay and research checks](FIXTURES.md)

The Tk desktop owns the preview and question field. Its native DeskDive helper uses Guide mode, a private Windows pipe, Console reply delivery, and the upstream Ollama-compatible brain transport to a temporary loopback bridge. Only text is displayed. The standard action-capable shell is excluded. There is no motor, tool invocation, physical input monitoring, automatic typing, microphone or clipboard integration. The upstream Win32 desktop constructor installs input hooks, so screen acquisition uses Pillow explicitly after consent. Each question stands alone against current visual memory. No conversational transcript is passed to the model. Logical reset is not secure erasure.

DeskMate builds against [DeskDive v0.5.2](https://github.com/lymvista/DeskDive/tree/629a2292328dca6d7052e32d193662d581e40d87). See [MIT](licenses/DeskDive-LICENSE-MIT), [Apache](licenses/DeskDive-LICENSE-APACHE), [NOTICE](licenses/DeskDive-NOTICE), [third-party notices](licenses/THIRD_PARTY_LICENSES) and [Qwen terms](licenses/Qwen-LICENSE). Prior attribution and license status remain unchanged. No new license is granted here.
