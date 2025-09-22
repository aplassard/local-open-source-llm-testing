#!/usr/bin/env python3
"""Evaluate local LLMs on a fixed task list with detailed timing/usage metrics."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

try:
    import psutil
except ImportError as exc:  # pragma: no cover - psutil is strongly recommended
    raise SystemExit(
        "psutil is required for memory measurements. Install it via `pip install psutil`."
    ) from exc

DEFAULT_TASKS: List[str] = [
    "Write a Python function fib(n) that returns the nth Fibonacci number using iteration.",
    "Write a Python function is_palindrome(s) that ignores non-alphanumerics and case.",
    "Write a Python function two_sum(nums, target) returning indices of two numbers that add to target.",
    "Write a Python function merge_sorted(a,b) that merges two sorted lists into one sorted list.",
    "Write a Python function factorial(n) iteratively; raise ValueError on negatives.",
    "Write a Python function dedupe(seq) preserving order.",
    "Write a Python function anagrams(a,b) True/False ignoring case and spaces.",
    "Write a Python function most_common_word(text) ignoring punctuation, returning (word,count).",
    "Write a Python function reverse_words(s) without using split().",
    "Write a Python function primes_upto(n) using sieve of Eratosthenes.",
]


@dataclass
class GenerationMetrics:
    task: str
    run: int
    engine: str
    model_handle: str
    prompt: str
    response: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    total_time_sec: float
    first_token_latency_sec: Optional[float]
    tokens_per_sec: Optional[float]
    completion_tokens_per_sec: Optional[float]
    avg_completion_latency_sec_per_token: Optional[float]
    peak_rss_bytes: int
    extra: Dict[str, Any]


def _dtype_from_string(value: Optional[str]):
    if value is None:
        return None
    try:
        import torch  # type: ignore
    except ImportError as exc:  # pragma: no cover - surfaced as a friendly message.
        raise SystemExit(
            "PyTorch is required for the transformers engine. Install it via `pip install torch`."
        ) from exc

    normalized = value.strip().lower()
    if not hasattr(torch, normalized):
        raise SystemExit(f"Unknown torch dtype '{value}'.")
    return getattr(torch, normalized)


def _ensure_output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_tasks(tasks_file: Optional[Path]) -> List[str]:
    if tasks_file is None:
        return list(DEFAULT_TASKS)
    if not tasks_file.exists():
        raise SystemExit(f"Tasks file '{tasks_file}' does not exist.")

    if tasks_file.suffix.lower() == ".json":
        try:
            parsed = json.loads(tasks_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Failed to parse JSON tasks file: {exc}") from exc
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            raise SystemExit("JSON tasks file must contain a list of strings.")
        tasks = [item.strip() for item in parsed if item.strip()]
    else:
        tasks = [line.strip() for line in tasks_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    if not tasks:
        raise SystemExit("No tasks found.")
    return tasks


class MemorySampler:
    """Poll process RSS in the background and report the peak value."""

    def __init__(self, interval_sec: float = 0.05) -> None:
        self._interval = interval_sec
        self._stop_event = threading.Event()
        self._peak_bytes = 0
        self._thread: Optional[threading.Thread] = None
        try:
            self._process = psutil.Process(os.getpid())
        except psutil.Error as exc:  # pragma: no cover - should not happen
            raise SystemExit(f"Unable to inspect current process memory usage: {exc}") from exc

    def start(self) -> None:
        if self._thread is not None:
            return
        try:
            self._peak_bytes = self._process.memory_info().rss
        except psutil.Error:
            self._peak_bytes = 0

        def _poll() -> None:
            while not self._stop_event.is_set():
                try:
                    rss = self._process.memory_info().rss
                except psutil.Error:
                    break
                if rss > self._peak_bytes:
                    self._peak_bytes = rss
                time.sleep(self._interval)

        self._thread = threading.Thread(target=_poll, daemon=True)
        self._thread.start()

    def stop(self) -> int:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
        return self._peak_bytes


class BaseRunner:
    def generate(self, prompt: str) -> Dict[str, Any]:  # pragma: no cover - interface contract
        raise NotImplementedError


class TransformersRunner(BaseRunner):
    def __init__(self, args: argparse.Namespace) -> None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise SystemExit(
                "transformers is required for the transformers engine. Install it via `pip install transformers`"
            ) from exc
        import torch

        if not args.model_id:
            raise SystemExit("--model-id is required for the transformers engine")

        self.tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = _dtype_from_string(args.dtype)
        model_kwargs: Dict[str, Any] = {}
        if dtype is not None:
            model_kwargs["torch_dtype"] = dtype
        self.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForCausalLM.from_pretrained(args.model_id, **model_kwargs)
        self.model.to(self.device)
        self.model.eval()
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.max_new_tokens = args.max_new_tokens
        self._torch = torch
        self._dtype = dtype
        try:
            self._parameter_count = int(self.model.num_parameters())  # type: ignore[misc]
        except TypeError:
            self._parameter_count = int(self.model.num_parameters(only_trainable=False))  # type: ignore[arg-type]
        except AttributeError:
            self._parameter_count = -1

    def generate(self, prompt: str) -> Dict[str, Any]:
        from transformers import TextIteratorStreamer

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs = dict(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            do_sample=self.temperature > 0,
            streamer=streamer,
        )

        first_token_time: Optional[float] = None
        generated_parts: List[str] = []

        def _generate() -> None:
            with self._torch.inference_mode():
                self.model.generate(**gen_kwargs)

        generation_thread = threading.Thread(target=_generate)
        start = time.perf_counter()
        generation_thread.start()

        for text in streamer:
            if text and first_token_time is None:
                first_token_time = time.perf_counter()
            generated_parts.append(text)

        generation_thread.join()
        end = time.perf_counter()

        completion_text = "".join(generated_parts)
        prompt_tokens = len(self.tokenizer.encode(prompt, add_special_tokens=False))
        completion_tokens = len(self.tokenizer.encode(completion_text, add_special_tokens=False))
        total_tokens = prompt_tokens + completion_tokens
        total_time = end - start
        ft_latency = None if first_token_time is None else first_token_time - start
        tokens_per_sec = total_tokens / total_time if total_time > 0 and total_tokens > 0 else None
        completion_tokens_per_sec = (
            completion_tokens / total_time if total_time > 0 and completion_tokens > 0 else None
        )
        avg_completion_latency = (
            total_time / completion_tokens if completion_tokens > 0 else None
        )

        extra = {
            "device": self.device,
            "torch_dtype": str(self._dtype) if self._dtype is not None else None,
            "model_parameters": None if self._parameter_count < 0 else self._parameter_count,
        }

        return {
            "response": completion_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "total_time_sec": total_time,
            "first_token_latency_sec": ft_latency,
            "tokens_per_sec": tokens_per_sec,
            "completion_tokens_per_sec": completion_tokens_per_sec,
            "avg_completion_latency_sec_per_token": avg_completion_latency,
            "extra": extra,
        }


class LlamaCppRunner(BaseRunner):
    def __init__(self, args: argparse.Namespace) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise SystemExit(
                "llama-cpp-python is required for the llama-cpp engine. Install it via `pip install llama-cpp-python`."
            ) from exc

        if not args.model_file:
            raise SystemExit("--model-file is required for the llama-cpp engine")

        self.llm = Llama(
            model_path=args.model_file,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers,
            seed=args.seed,
            logits_all=False,
            f16_kv=True,
        )
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.max_new_tokens = args.max_new_tokens
        self._n_ctx = args.n_ctx
        self._n_gpu_layers = args.n_gpu_layers

    def generate(self, prompt: str) -> Dict[str, Any]:
        first_token_time: Optional[float] = None
        completion_text_parts: List[str] = []
        usage: Dict[str, int] = {}
        start = time.perf_counter()

        for chunk in self.llm.create_completion(
            prompt=prompt,
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            stream=True,
        ):
            text = chunk["choices"][0].get("text", "")
            if text:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                completion_text_parts.append(text)
            if "usage" in chunk:
                usage = chunk["usage"]

        end = time.perf_counter()
        completion_text = "".join(completion_text_parts)

        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if prompt_tokens is None or completion_tokens is None:
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
        total_tokens = prompt_tokens + completion_tokens
        total_time = end - start
        ft_latency = None if first_token_time is None else first_token_time - start
        tokens_per_sec = total_tokens / total_time if total_time > 0 and total_tokens > 0 else None
        completion_tokens_per_sec = (
            completion_tokens / total_time if total_time > 0 and completion_tokens > 0 else None
        )
        avg_completion_latency = (
            total_time / completion_tokens if completion_tokens > 0 else None
        )

        extra = {
            "n_ctx": self._n_ctx,
            "n_gpu_layers": self._n_gpu_layers,
        }

        return {
            "response": completion_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "total_time_sec": total_time,
            "first_token_latency_sec": ft_latency,
            "tokens_per_sec": tokens_per_sec,
            "completion_tokens_per_sec": completion_tokens_per_sec,
            "avg_completion_latency_sec_per_token": avg_completion_latency,
            "extra": extra,
        }


class OllamaRunner(BaseRunner):
    def __init__(self, args: argparse.Namespace) -> None:
        if not args.model_id:
            raise SystemExit("--model-id is required for the ollama engine")
        self.model_id = args.model_id
        base_url = args.ollama_base_url.rstrip("/")
        self.endpoint = f"{base_url}/api/generate"
        self.max_new_tokens = args.max_new_tokens
        self.temperature = args.temperature
        self.top_p = args.top_p

    def generate(self, prompt: str) -> Dict[str, Any]:
        import json as _json
        from urllib import request as _request
        from urllib.error import HTTPError as _HTTPError, URLError as _URLError

        payload = {
            "model": self.model_id,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "num_predict": self.max_new_tokens,
            },
        }

        data = _json.dumps(payload).encode("utf-8")
        req = _request.Request(
            self.endpoint,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        start = time.perf_counter()
        first_token_time: Optional[float] = None
        completion_text_parts: List[str] = []
        prompt_tokens: Optional[int] = None
        completion_tokens: Optional[int] = None
        total_time_sec: Optional[float] = None
        extra: Dict[str, Any] = {}

        try:
            with _request.urlopen(req) as resp:
                for raw_line in resp:
                    if not raw_line.strip():
                        continue
                    chunk = _json.loads(raw_line)
                    if chunk.get("error"):
                        raise SystemExit(f"Ollama error: {chunk['error']}")
                    if chunk.get("done"):
                        total_time_sec = chunk.get("total_duration", 0) / 1_000_000_000 if chunk.get("total_duration") else None
                        prompt_tokens = chunk.get("prompt_eval_count", prompt_tokens)
                        completion_tokens = chunk.get("eval_count", completion_tokens)
                        extra = {
                            "load_duration_ns": chunk.get("load_duration"),
                            "prompt_eval_duration_ns": chunk.get("prompt_eval_duration"),
                            "eval_duration_ns": chunk.get("eval_duration"),
                        }
                        break

                    text = chunk.get("response", "")
                    if text:
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        completion_text_parts.append(text)
        except _HTTPError as exc:
            raise SystemExit(f"Failed to contact Ollama server (HTTP {exc.code}): {exc.read().decode().strip()}" ) from exc
        except _URLError as exc:
            raise SystemExit(f"Failed to reach Ollama server: {exc.reason}") from exc

        end = time.perf_counter()

        completion_text = "".join(completion_text_parts)
        total_time = total_time_sec if total_time_sec is not None else (end - start)
        prompt_tokens = prompt_tokens or 0
        completion_tokens = completion_tokens or 0
        total_tokens = prompt_tokens + completion_tokens
        ft_latency = None if first_token_time is None else first_token_time - start
        tokens_per_sec = total_tokens / total_time if total_time > 0 and total_tokens > 0 else None
        completion_tokens_per_sec = (
            completion_tokens / total_time if total_time > 0 and completion_tokens > 0 else None
        )
        avg_completion_latency = (
            total_time / completion_tokens if completion_tokens > 0 else None
        )

        return {
            "response": completion_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "total_time_sec": total_time,
            "first_token_latency_sec": ft_latency,
            "tokens_per_sec": tokens_per_sec,
            "completion_tokens_per_sec": completion_tokens_per_sec,
            "avg_completion_latency_sec_per_token": avg_completion_latency,
            "extra": extra,
        }


def build_runner(args: argparse.Namespace) -> BaseRunner:
    if args.engine == "transformers":
        return TransformersRunner(args)
    if args.engine == "llama-cpp":
        return LlamaCppRunner(args)
    if args.engine == "ollama":
        return OllamaRunner(args)
    raise SystemExit(f"Unsupported engine {args.engine}")


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate local LLMs on fixed programming tasks.")
    parser.add_argument("--engine", choices=["transformers", "llama-cpp", "ollama"], required=True)
    parser.add_argument("--model-id", help="Hugging Face model id (for transformers engine)")
    parser.add_argument("--model-file", help="Path to GGUF model (for llama-cpp engine)")
    parser.add_argument("--ollama-base-url", default="http://127.0.0.1:11434", help="Base URL for Ollama when using the ollama engine")
    parser.add_argument("--device", help="Device string for transformers models (e.g. cuda:0)")
    parser.add_argument("--dtype", help="Torch dtype string, e.g. float16, bfloat16")
    parser.add_argument("--n-gpu-layers", type=int, default=0, help="Number of GPU layers for llama-cpp")
    parser.add_argument("--n-ctx", type=int, default=4096, help="Context window for llama-cpp models")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repeat", type=int, default=2, help="Number of full passes over the task list")
    parser.add_argument("--seed", type=int, default=42, help="Seed used by llama-cpp")
    parser.add_argument("--tasks-file", type=Path, help="Optional file with custom tasks")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--tag", help="Optional tag to include in the results filename")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print metrics to stdout")
    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    tasks = _load_tasks(args.tasks_file)
    output_dir = _ensure_output_dir(Path(args.output_dir))
    runner = build_runner(args)

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    safe_model_name = (args.model_id or args.model_file or "model").replace("/", "-").replace(":", "-")
    tag_part = f"_{args.tag}" if args.tag else ""
    output_path = output_dir / f"{safe_model_name}_{args.engine}_{timestamp}{tag_part}.json"

    all_metrics: List[GenerationMetrics] = []

    for run in range(1, args.repeat + 1):
        for task in tasks:
            memory_sampler = MemorySampler()
            memory_sampler.start()
            try:
                generation_result = runner.generate(task)
            finally:
                peak_rss = memory_sampler.stop()

            metrics = GenerationMetrics(
                task=task,
                run=run,
                engine=args.engine,
                model_handle=args.model_id or args.model_file or "unknown",
                prompt=task,
                response=generation_result["response"],
                prompt_tokens=int(generation_result["prompt_tokens"]),
                completion_tokens=int(generation_result["completion_tokens"]),
                total_tokens=int(generation_result["total_tokens"]),
                total_time_sec=float(generation_result["total_time_sec"]),
                first_token_latency_sec=(
                    None
                    if generation_result["first_token_latency_sec"] is None
                    else float(generation_result["first_token_latency_sec"])
                ),
                tokens_per_sec=(
                    None
                    if generation_result["tokens_per_sec"] is None
                    else float(generation_result["tokens_per_sec"])
                ),
                completion_tokens_per_sec=(
                    None
                    if generation_result["completion_tokens_per_sec"] is None
                    else float(generation_result["completion_tokens_per_sec"])
                ),
                avg_completion_latency_sec_per_token=(
                    None
                    if generation_result["avg_completion_latency_sec_per_token"] is None
                    else float(generation_result["avg_completion_latency_sec_per_token"])
                ),
                peak_rss_bytes=int(peak_rss),
                extra=generation_result.get("extra", {}),
            )
            all_metrics.append(metrics)
            if args.pretty:
                print(json.dumps(asdict(metrics), indent=2))

    with output_path.open("w", encoding="utf-8") as fh:
        json.dump([asdict(m) for m in all_metrics], fh, indent=2)

    print(f"Saved metrics for {len(all_metrics)} runs to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
