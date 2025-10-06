#!/usr/bin/env python3
"""Generate an interactive dashboard for local LLM benchmark runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover - dependency hint
    raise SystemExit(
        "Missing optional dependency 'pandas'. Install it with `uv pip install pandas plotly`."
    ) from exc

try:
    import plotly.express as px
    import plotly.io as pio
except ImportError as exc:  # pragma: no cover - dependency hint
    raise SystemExit(
        "Missing optional dependency 'plotly'. Install it with `uv pip install plotly`."
    ) from exc


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize evaluation results.")
    parser.add_argument(
        "results_dir",
        nargs="?",
        default="results",
        help="Directory containing JSON result files (default: results)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="results/results_dashboard.html",
        help="Path to the generated HTML dashboard (default: results/results_dashboard.html)",
    )
    return parser.parse_args(argv)


def discover_json_files(results_dir: Path) -> List[Path]:
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")
    return sorted(path for path in results_dir.iterdir() if path.suffix.lower() == ".json")


def flatten_record(record: Dict) -> Dict:
    flat = dict(record)
    extra = flat.pop("extra", {}) or {}
    for key, value in extra.items():
        flat[f"extra_{key}"] = value
    return flat


def iter_records(json_files: Iterable[Path]) -> Iterable[Dict]:
    for path in json_files:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if not isinstance(payload, list):
            raise ValueError(f"Expected list payload in {path}, received {type(payload).__name__}")
        for item in payload:
            if not isinstance(item, dict):
                raise ValueError(
                    f"Expected object entries in {path}, received {type(item).__name__}"
                )
            flat = flatten_record(item)
            flat["source_file"] = path.name
            yield flat


def prepare_dataframe(json_files: Iterable[Path]) -> pd.DataFrame:
    records = list(iter_records(json_files))
    if not records:
        raise ValueError("No records found to visualize")
    df = pd.DataFrame(records)

    # Convert numeric columns that may come in as strings
    numeric_columns = [
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "total_time_sec",
        "tokens_per_sec",
        "completion_tokens_per_sec",
        "avg_completion_latency_sec_per_token",
        "peak_rss_bytes",
        "extra_load_duration_ns",
        "extra_prompt_eval_duration_ns",
        "extra_eval_duration_ns",
    ]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df["model_variant"] = df["model_handle"].str.split(":").str[-1]
    df["quant_family"] = df["model_variant"].str.split("_").str[0]
    df["peak_rss_mb"] = df["peak_rss_bytes"] / (1024 * 1024)
    df["run_id"] = df["source_file"].str.extract(r"(\\d{8}-\\d{6})")
    return df


def build_dashboard(df: pd.DataFrame, title: str) -> str:
    variant_order = (
        df.groupby("model_variant")["tokens_per_sec"].median().sort_values(ascending=False)
    )

    fig_latency = px.box(
        df,
        x="model_variant",
        y="tokens_per_sec",
        color="model_variant",
        category_orders={"model_variant": variant_order.index.tolist()},
        points="all",
        hover_data={
            "task": True,
            "tokens_per_sec": ".2f",
            "total_time_sec": ".2f",
            "completion_tokens": True,
        },
        title="Throughput (tokens/sec) by Quantized Variant",
    )
    fig_latency.update_layout(showlegend=False, xaxis_title="Model Variant", yaxis_title="Tokens / sec")

    fig_scatter = px.scatter(
        df,
        x="total_tokens",
        y="total_time_sec",
        size="completion_tokens",
        color="model_variant",
        hover_data={
            "task": True,
            "tokens_per_sec": ".2f",
            "avg_completion_latency_sec_per_token": ".4f",
            "peak_rss_mb": ".1f",
            "run_id": True,
        },
        title="Token Count vs Total Runtime",
    )
    fig_scatter.update_layout(xaxis_title="Total Tokens", yaxis_title="Total Time (sec)")

    summary = (
        df.groupby("model_variant")
        .agg(
            runs=("run", "count"),
            mean_tokens_per_sec=("tokens_per_sec", "mean"),
            mean_completion_tokens_per_sec=("completion_tokens_per_sec", "mean"),
            median_latency_ms=("avg_completion_latency_sec_per_token", lambda s: s.median() * 1e3),
            peak_rss_mb=("peak_rss_mb", "mean"),
        )
        .sort_values("mean_tokens_per_sec", ascending=False)
    )
    summary = summary.round(
        {
            "mean_tokens_per_sec": 2,
            "mean_completion_tokens_per_sec": 2,
            "median_latency_ms": 2,
            "peak_rss_mb": 2,
        }
    )

    fig_summary = px.bar(
        summary.reset_index(),
        x="model_variant",
        y="mean_tokens_per_sec",
        color="median_latency_ms",
        hover_data={
            "runs": True,
            "mean_completion_tokens_per_sec": True,
            "peak_rss_mb": True,
        },
        labels={"mean_tokens_per_sec": "Avg tokens/sec", "median_latency_ms": "Median latency (ms/token)"},
        title="Average Throughput vs Median Token Latency",
        color_continuous_scale="Turbo",
    )
    fig_summary.update_layout(xaxis_title="Model Variant", yaxis_title="Avg tokens/sec")

    top_tasks = (
        df.groupby(["task", "model_variant"])["tokens_per_sec"].mean().reset_index()
    )
    if len(top_tasks["task"].unique()) > 20:
        frequent = (
            df.groupby("task")["task"].count().sort_values(ascending=False).head(12).index
        )
        top_tasks = top_tasks[top_tasks["task"].isin(frequent)]
    fig_heatmap = px.density_heatmap(
        top_tasks,
        x="model_variant",
        y="task",
        z="tokens_per_sec",
        color_continuous_scale="Plasma",
        title="Task-level Throughput Heatmap",
    )

    figure_html_parts = []
    for idx, fig in enumerate((fig_latency, fig_scatter, fig_summary, fig_heatmap)):
        include_js = "cdn" if idx == 0 else False
        figure_html_parts.append(pio.to_html(fig, full_html=False, include_plotlyjs=include_js))

    table_html = summary.reset_index().rename(
        columns={
            "model_variant": "Model variant",
            "runs": "Runs",
            "mean_tokens_per_sec": "Avg tokens/sec",
            "mean_completion_tokens_per_sec": "Avg completion tokens/sec",
            "median_latency_ms": "Median latency (ms/token)",
            "peak_rss_mb": "Avg peak RSS (MiB)",
        }
    ).to_html(index=False, classes="summary-table")

    html = f"""
<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <title>{title}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      margin: 0;
      padding: 1.5rem;
      background: #0f172a;
      color: #e2e8f0;
    }}
    h1 {{
      margin-top: 0;
      font-size: 2.25rem;
      letter-spacing: 0.02em;
    }}
    p.meta {{
      color: #94a3b8;
    }}
    .grid {{
      display: grid;
      gap: 1.5rem;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    }}
    .card {{
      background: rgba(15, 23, 42, 0.85);
      border-radius: 16px;
      padding: 1rem;
      box-shadow: 0 20px 45px rgba(15, 23, 42, 0.4);
      backdrop-filter: blur(12px);
    }}
    table.summary-table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 1rem;
    }}
    table.summary-table th,
    table.summary-table td {{
      padding: 0.5rem 0.75rem;
      text-align: left;
      border-bottom: 1px solid rgba(148, 163, 184, 0.25);
    }}
    table.summary-table thead th {{
      color: #fbbf24;
      text-transform: uppercase;
      font-size: 0.75rem;
      letter-spacing: 0.08em;
    }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <p class=\"meta\">{len(df)} runs • {df['model_variant'].nunique()} model variants • {df['task'].nunique()} tasks</p>
  <div class=\"card\">
    <h2>Variant Summary</h2>
    {table_html}
  </div>
  <div class=\"grid\">
    {''.join(f"<div class='card'>{fragment}</div>" for fragment in figure_html_parts)}
  </div>
</body>
</html>
"""
    return html


def main(argv: Sequence[str]) -> int:
    args = parse_args(argv)
    results_dir = Path(args.results_dir).resolve()
    json_files = discover_json_files(results_dir)
    df = prepare_dataframe(json_files)
    html = build_dashboard(df, title="Local LLM Benchmark Dashboard")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    print(f"Dashboard written to {output_path}")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
