"""Benchmark llama-server (OpenAI-compatible) for TTFT, latency, and peak VRAM (pynvml)."""

from __future__ import annotations

import base64
import mimetypes
import threading
import time
from pathlib import Path
from typing import Any

from train.dataset import SYSTEM_COT, SYSTEM_DIRECT, USER_PROMPT

try:
    import pynvml
except ImportError:
    pynvml = None


class VRAMMonitor:
    """Background NVML polling thread capturing peak GPU memory usage in GB."""

    def __init__(self, device_index: int = 0, poll_interval_ms: int = 50) -> None:
        self.device_index = device_index
        self.interval_s = poll_interval_ms / 1000.0
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle: Any = None

    def start(self) -> None:
        if pynvml is None:
            return
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def _poll(self) -> None:
        while not self._stop.is_set():
            info = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            if info.used > self.peak_bytes:
                self.peak_bytes = info.used
            time.sleep(self.interval_s)

    def stop(self) -> float | None:
        if self._thread is None:
            return None
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
        return round(self.peak_bytes / (1024 ** 3), 3)


def _image_data_url(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(image_path))
    mime_type = mime_type or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


def run_llamacpp_inference(
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    schema: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run streaming inference via llama-server and record TTFT, total latency, and peak VRAM."""
    from openai import OpenAI

    server = cfg["server"]
    dec = cfg["decoding"]
    mode = dec.get("mode", "direct_json")
    system_prompt = SYSTEM_COT if mode == "cot_json" else SYSTEM_DIRECT

    client = OpenAI(base_url=server["base_url"], api_key="EMPTY")
    monitor = VRAMMonitor(poll_interval_ms=int(cfg["hardware"].get("poll_interval_ms", 50)))
    monitor.start()

    outputs: list[dict[str, Any]] = []
    ttfts: list[float] = []
    totals: list[float] = []

    try:
        for rec in records:
            img_url = _image_data_url(Path(rec["image_path"]))
            extra_kwargs: dict[str, Any] = {}
            if dec.get("use_json_grammar") and schema is not None:
                extra_kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "siamdoc", "schema": schema},
                }

            t0 = time.perf_counter()
            ttft_ms: float | None = None
            chunks: list[str] = []

            stream = client.chat.completions.create(
                model=server.get("model_alias", "siamdoc"),
                temperature=float(dec.get("temperature", 0.0)),
                max_tokens=int(dec.get("max_tokens", 1536)),
                stream=True,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": USER_PROMPT},
                            {"type": "image_url", "image_url": {"url": img_url}},
                        ],
                    },
                ],
                **extra_kwargs,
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
                    "doc_id": rec.get("doc_id"),
                    "ground_truth": rec["ground_truth"],
                    "raw_output": "".join(chunks),
                    "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
                    "total_ms": round(total_ms, 2),
                }
            )
    finally:
        peak_vram_gb = monitor.stop()

    def _median(vals: list[float]) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        mid = len(s) // 2
        return round(s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2.0, 2)

    perf = {
        "median_ttft_ms": _median(ttfts),
        "median_total_ms": _median(totals),
        "peak_vram_gb": peak_vram_gb,
        "use_json_grammar": bool(dec.get("use_json_grammar", False)),
    }
    return outputs, perf
