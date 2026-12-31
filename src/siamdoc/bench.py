"""Streaming llama-server benchmark measuring TTFT, latency, and peak VRAM (NVML).

Ref: https://github.com/ggml-org/llama.cpp
"""

from __future__ import annotations

import statistics
import threading
import time
from pathlib import Path
from typing import Any

from siamdoc.dataset import route_submission
from siamdoc.io import encode_image_data_url, get_prompts

try:
    import pynvml
except ImportError:
    pynvml = None


class VRAMMonitor:
    def __init__(self, device_index: int = 0, poll_interval_ms: int = 50) -> None:
        self.device_index = device_index
        self.interval_s = poll_interval_ms / 1000.0
        self.peak_bytes = 0
        self.peak_gb: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle: Any = None

    def _poll(self) -> None:
        while not self._stop.is_set():
            used = pynvml.nvmlDeviceGetMemoryInfo(self._handle).used
            self.peak_bytes = max(self.peak_bytes, used)
            time.sleep(self.interval_s)

    def __enter__(self) -> VRAMMonitor:
        if pynvml is not None:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=2.0)
        pynvml.nvmlShutdown()
        self.peak_gb = round(self.peak_bytes / (1024**3), 3)


def run_llamacpp_inference(
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    task: str = "thai_doc",
    schema: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from openai import OpenAI

    server, dec = cfg["server"], cfg["decoding"]
    mode = dec.get("mode", "direct_json")
    sys_prompt, default_user = get_prompts(task, mode)
    client = OpenAI(base_url=server["base_url"], api_key="EMPTY")
    extra: dict[str, Any] = {}
    if dec.get("use_json_grammar") and schema is not None:
        extra["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "siamdoc", "schema": schema},
        }

    outputs, ttfts, totals = [], [], []
    with VRAMMonitor(poll_interval_ms=int(cfg["hardware"].get("poll_interval_ms", 50))) as mon:
        for rec in records:
            if task == "code_grade":
                routed = route_submission(rec)
                content = [{"type": "text", "text": routed["text"]}] + [
                    {"type": "image_url", "image_url": {"url": encode_image_data_url(p)}}
                    for p in routed["image_paths"]
                ]
            else:
                content = [
                    {"type": "text", "text": default_user},
                    {
                        "type": "image_url",
                        "image_url": {"url": encode_image_data_url(Path(rec["image_path"]))},
                    },
                ]

            t0, ttft_ms, chunks = time.perf_counter(), None, []
            stream = client.chat.completions.create(
                model=server.get("model_alias", "siamdoc"),
                temperature=float(dec.get("temperature", 0.0)),
                max_tokens=int(dec.get("max_tokens", 1536)),
                stream=True,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": content},
                ],
                **extra,
            )
            for event in stream:
                delta = event.choices[0].delta.content if event.choices else None
                if delta:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(delta)

            total_ms = (time.perf_counter() - t0) * 1000.0
            if ttft_ms is not None:
                ttfts.append(ttft_ms)
            totals.append(total_ms)
            outputs.append(
                {
                    "doc_id": rec.get("doc_id") or rec.get("submission_id"),
                    "ground_truth": rec["ground_truth"],
                    "raw_output": "".join(chunks),
                    "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
                    "total_ms": round(total_ms, 2),
                }
            )

    return outputs, {
        "median_ttft_ms": round(statistics.median(ttfts), 2) if ttfts else None,
        "median_total_ms": round(statistics.median(totals), 2) if totals else None,
        "peak_vram_gb": mon.peak_gb,
        "use_json_grammar": bool(dec.get("use_json_grammar", False)),
    }
