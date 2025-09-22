# Agent Working Notes

This repository is set up for local LLM evaluation experiments. When acting as an automation or coding agent on this project, keep the following in mind:

## Environment
- Use `./setup.sh` to provision the `.venv` via `uv`. It installs both the `transformers` and `llama-cpp` stacks by default; toggle `INSTALL_TRANSFORMERS` or `INSTALL_LLAMA_CPP` to slim the environment.
- Metal acceleration for `llama-cpp-python` is enabled automatically on macOS (`CMAKE_ARGS=-DLLAMA_METAL=on`). Override `CMAKE_ARGS` before running `setup.sh` to change build flags.

## Scripts
- `evaluate_model.py` is the core runner. Prefer using `.venv/bin/python evaluate_model.py ...` to avoid leaking dependencies globally.
- `download_models.sh` warms the default GGUF checkpoint set by invoking `ollama run ...`. Make sure the Ollama service is running and authenticated.
- `run_models.sh` now talks to the Ollama HTTP API (`engine=ollama`). Update the `MODELS` array to add or tweak tags, and set `OLLAMA_BASE_URL` or `--ollama-base-url` if the daemon runs elsewhere. Switch back to `engine=llama-cpp` only when you have local GGUF files available.
- Keep the task list consistent unless intentionally changing the benchmark. Supply `--tasks-file` to override without modifying source code.

## Metrics & Output
- Results live under `results/` as JSON arrays. Do not commit large result files unless explicitly requested.
- Peak memory usage is sampled in-process at 50 ms intervals; there is no external system monitor integration yet.

## Development Practices
- Use ASCII for code and docs unless a file already contains Unicode.
- Run shell commands from the project root and prefer `uv pip`/`uv run` inside the virtual environment.
- Remember that the full `openai/gpt-oss-20b` model is not practical on the Mac Studio without additional compression; plan experiments around quantised checkpoints or remote hardware.

## Useful Commands
```bash
./setup.sh                         # create the UV-managed virtual environment
. .venv/bin/activate                # enter the environment for ad-hoc work
./run_models.sh PRETTY=1 RUN_COUNT=1  # quick smoke pass over all configured models
python evaluate_model.py --help     # list available flags and engines
```

These notes are intentionally lightweight; expand them as the project grows or new automation workflows emerge.
