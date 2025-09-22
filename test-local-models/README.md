# Local LLM Benchmark Harness

This personal project benchmarks local large language models against a set of small programming prompts. It currently targets the `openai/gpt-oss-20b` family through the quantised GGUF builds hosted by the local Ollama runtime so you can compare multiple compression levels on the same hardware.

## Features
- Reproducible task list with two passes per model to capture warm vs. warm-cache timings.
- Detailed per-task metrics: total time, prompt/response token counts, latency to first token, tokens per second, and peak RSS.
- Simple switch between `transformers` and `llama-cpp` engines via a single Python entry point.
- Batch driver script for comparing multiple checkpoints with shared sampling parameters.

## Requirements
- macOS (tested on a 2023 Mac Studio, 48 GB RAM) or Linux.
- Python 3.10+ (installed automatically inside a virtual environment).
- [`uv`](https://docs.astral.sh/uv/) available on the `PATH`.
- Local copies of the model weights:
  - `mradermacher/gpt-oss-20b-GGUF` checkpoints cached by Ollama (the helper script runs `ollama run` for each quant to warm the cache).
  - Optional: a self-managed transformers checkpoint if you have bigger hardware and set `INSTALL_TRANSFORMERS=1 ENABLE_TRANSFORMERS=1`.

## Quick Start
1. Install `uv` if you have not done so:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. Bootstrap the virtual environment and Python dependencies:
   ```bash
   ./setup.sh
   ```
   - The script installs `llama-cpp-python` by default and skips `transformers`. Set `INSTALL_TRANSFORMERS=1` if you have hardware for the full model.
   - On Apple Silicon the script enables Metal acceleration for `llama-cpp-python` automatically (`CMAKE_ARGS=-DLLAMA_METAL=on`).
3. Install and sign in to [Ollama](https://ollama.com/) if you have not already, then fetch the quantised checkpoints in one go (this also warms the local cache for later evaluations):
   ```bash
   ./download_models.sh
   ```
   - Each command seeds Ollama’s cache under `~/.ollama`. `run_models.sh` communicates with the Ollama HTTP API directly; no manual GGUF copying is required.
   - If you prefer to keep a standalone GGUF directory, download the files via `huggingface-cli` into `models/` and switch the engine back to `llama-cpp`.
4. Run the batch evaluation across all configured quantisations:
   ```bash
   ./run_models.sh
   ```
   Override defaults with environment variables, e.g. `RUN_COUNT=3`, `MAX_NEW_TOKENS=256`, `PRETTY=1`, `GGUF_DIR=/path/to/weights`.
   Set `ENABLE_TRANSFORMERS=1` if you really want to invoke the (very large) `transformers` checkpoint.

## Single Model Invocation
Run the Python evaluator directly for ad-hoc experiments against the running Ollama instance:
```bash
. .venv/bin/activate
python evaluate_model.py \
  --engine ollama \
  --model-id hf.co/mradermacher/gpt-oss-20b-GGUF:Q3_K_M \
  --max-new-tokens 256 \
  --pretty
```
Ensure the Ollama service (`ollama serve` or the desktop app) is running so the evaluator can reach `http://127.0.0.1:11434`. If you later experiment on hardware that can host the full checkpoint, replace `--engine`/`--model-id` with `--engine transformers --model-id openai/gpt-oss-20b --device cuda` (or similar), set `INSTALL_TRANSFORMERS=1` before `./setup.sh`, and export `ENABLE_TRANSFORMERS=1` for the batch runner.

## Output
Each run writes a JSON file under `results/` named with the model handle, engine, timestamp, and optional tag (from the model spec `name=`). Missing GGUF files are automatically skipped. Every entry contains:
- Request/response text
- Token counts (prompt, completion, total)
- Total time and first-token latency
- Throughput metrics (`tokens_per_sec`, `completion_tokens_per_sec`, average completion latency per token)
- Peak RSS sampled at 50 ms intervals

Use these JSON artifacts for downstream analysis in a notebook or data frame tool of your choice.

## Customising
- Edit the task list by supplying `--tasks-file path/to/tasks.txt` when calling `evaluate_model.py` or by adjusting `DEFAULT_TASKS` in the script.
- Add new model configs by appending to the `MODELS` array in `run_models.sh`.
- Toggle sampling behaviour per model (`temperature`, `top_p`, `max_new_tokens`, etc.) via the key-value pairs inside each spec.
- Select an Ollama model per run by updating the `MODELS` array in `run_models.sh` (e.g., switch to other tags or custom names).
- Point the evaluator at a remote Ollama host with `--ollama-base-url http://remote:11434` or by exporting `OLLAMA_HOST`/`OLLAMA_PORT` before starting the daemon.

### Default Quantised Line-up
`run_models.sh` is preloaded with the following GGUF checkpoints (all sourced from the Hugging Face repository above) and will invoke them via the local Ollama API:

- `gpt-oss-20b-Q2_K.gguf`
- `gpt-oss-20b-Q3_K_S.gguf`
- `gpt-oss-20b-Q3_K_M.gguf`
- `gpt-oss-20b-Q3_K_L.gguf`
- `gpt-oss-20b-IQ4_XS.gguf`
- `gpt-oss-20b-Q4_K_S.gguf`
- `gpt-oss-20b-Q4_K_M.gguf`
- `gpt-oss-20b-Q5_K_S.gguf`
- `gpt-oss-20b-Q5_K_M.gguf`
- `gpt-oss-20b-Q6_K.gguf`
- `gpt-oss-20b-Q8_0.gguf`

Update or trim this list to match the weights you have on disk.

## Notes for Apple Silicon Macs
- 4-bit (and similar) GGUF quantisations are the most practical choice; the full 20B checkpoint is larger than the available unified memory and is excluded from the default scripts.
- Metal-backed `llama-cpp-python` dramatically improves throughput; the setup script enables it automatically, but you can set `CMAKE_ARGS` yourself before running `setup.sh` for finer control.
- Monitor unified memory usage during the first pass. The second pass benefits from macOS’s file cache, highlighting the hot vs. cold start difference the scripts report.

## License
Personal project; review upstream model licenses before redistributing weights or outputs.
