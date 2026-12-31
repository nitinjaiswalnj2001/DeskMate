# Local verification

Based on DeskMate main 3e1f556. A separate Git index export built the fixture executable with no project sibling imports. The build fetched the pinned DeskDive tag from a local Git mirror and compiled against cached Cargo dependencies in offline mode. Windows x64, Rust GNU 1.101, MSYS2 GCC, Python 3.12 and RTX 5050 Laptop GPU. The machine already had Python dependencies, the pinned base and adapter. Fresh internet downloads, third-party installs and a second machine were not tested.

| Entry point | Result |
|---|---|
| python -B deskmate.py mock | Both generated scenes passed Console delivery and session assertions. Fixed simulated responses only. |
| python -B smoke.py | CPU checksum, strict load, deterministic replay, history sensitivity and reset passed. |
| python -B deskmate.py gpu --scene red | Internal memory chose red, latest unknown, reset yellow. Query times 3508, 583 and 762 ms respectively. |
| python -B deskmate.py external --model qwen3.5:4b --scene red | Local Ollama received 3, 1 and 0 images respectively. All answers unknown. Query times 1094, 710 and 497 ms. |
| python -B test_fixture.py | Generated pixels, Console output, external history, text-only rejection and mocked OpenAI-compatible payload checks. |

The initial Ollama cold call hit the brain progress timeout. The successful run checked a generated blue image before the scene. Times include rendering and IPC but exclude model loading and that check. Both model runs used one red interruption. They differ in runtime, quantization, prompt and scoring. These are smoke checks, not comparative accuracy evidence. The published benchmark figures in README refer to earlier research runs.

A native Windows pipe and loopback sockets must be available. No live desktop, terminal key injection, audio input, GUI overlay, remote server or action-capable daemon was tested. The fixture runner prints choice lines, saves the rendered Live tab in a local HTML file and exits.
