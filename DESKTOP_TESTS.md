# Windows desktop verification

Base baac7633d56f0674a4c56d109940d5c1d13bab9a. New native debug helper built in the isolated product checkout using cached pinned source and Cargo dependencies. Existing local Python dependencies and weights were reused. Follow README setup first.

~~~powershell
.\DeskMate.cmd --check --mode internal
.\DeskMate.cmd --check --mode ollama --model qwen3.5:4b
~~~

Both runs used real models. The automated check starts the actual Tk event loop with the window hidden, supplies six generated frames, submits “What is the current project status and what was it earlier?”, checks reply delivery through the DeskDive Console and Tk transcript, resets and stops. The native Console uses a TestBackend terminal surface and inert control backends. The daemon pipe and brain transport are real. PASS means delivery and lifecycle checks succeeded. It does not score the reply.

| Backend | Delivery / reset / stop | Answer on READY → BLOCKED → READY |
| --- | --- | --- |
| Internal NF4 + saved adapter | Passed | Correct sequence and current READY. The repeated conclusion cut off at 80 tokens. |
| Local Ollama qwen3.5:4b | Passed | Incorrect current BLOCKED. It missed the return to READY. |

[Raw replies](desktop_checks.json) contain the generated-board outputs. A separate replay through External.observe retained three JPEGs totaling 113634 bytes, with blue, red, blue status panels in order. This verifies writer retention locally. It cannot identify where downstream interpretation failed. One example cannot rank these models.

An earlier internal run stopped on the host memory guard. The revised decoder shares the GPU embedding and output weights. A successful decode sample reported 4218 MiB device use and 57 °C. This is a snapshot, not a hardware minimum.

No live screen, physical controls, visible-window manual inspection, hosted service, OpenAI-compatible endpoint, fresh network installation or extended use was tested. This is a custom Guide desktop with a limited local provider set. Stock tray, automation and voice features are excluded.
