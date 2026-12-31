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
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._gpu_handle: Any = None

    def _poll_memory(self) -> None:
        while not self._stop_event.is_set():
            memory_info = pynvml.nvmlDeviceGetMemoryInfo(self._gpu_handle)
            self.peak_bytes = max(self.peak_bytes, memory_info.used)
            time.sleep(self.interval_s)

    def __enter__(self) -> VRAMMonitor:
        if pynvml is not None:
            pynvml.nvmlInit()
            self._gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._thread = threading.Thread(target=self._poll_memory, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        if self._thread is None:
            return
        self._stop_event.set()
        self._thread.join(timeout=2.0)
        pynvml.nvmlShutdown()
        self.peak_gb = round(self.peak_bytes / (1024**3), 3)


def _build_user_content(
    record: dict[str, Any], task: str, default_user_prompt: str
) -> list[dict[str, Any]]:
    if task == "code_grade":
        routed = route_submission(record)
        content: list[dict[str, Any]] = [{"type": "text", "text": routed["text"]}]
        for image_path in routed["image_paths"]:
            content.append(
                {"type": "image_url", "image_url": {"url": encode_image_data_url(image_path)}}
            )
        return content

    image_url = encode_image_data_url(Path(record["image_path"]))
    return [
        {"type": "text", "text": default_user_prompt},
        {"type": "image_url", "image_url": {"url": image_url}},
    ]


def run_llamacpp_inference(
    records: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    task: str = "thai_doc",
    schema: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from openai import OpenAI

    server_cfg = config["server"]
    decoding_cfg = config["decoding"]
    mode = decoding_cfg.get("mode", "direct_json")
    system_prompt, default_user_prompt = get_prompts(task, mode)

    client = OpenAI(base_url=server_cfg["base_url"], api_key="EMPTY")
    request_kwargs: dict[str, Any] = {}
    if decoding_cfg.get("use_json_grammar") and schema is not None:
        request_kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "siamdoc", "schema": schema},
        }

    outputs: list[dict[str, Any]] = []
    ttft_list_ms: list[float] = []
    total_list_ms: list[float] = []
    poll_interval_ms = int(config["hardware"].get("poll_interval_ms", 50))

    with VRAMMonitor(poll_interval_ms=poll_interval_ms) as vram_monitor:
        for record in records:
            user_content = _build_user_content(record, task, default_user_prompt)
            start_time = time.perf_counter()
            ttft_ms: float | None = None
            chunks: list[str] = []

            stream = client.chat.completions.create(
                model=server_cfg.get("model_alias", "siamdoc"),
                temperature=float(decoding_cfg.get("temperature", 0.0)),
                max_tokens=int(decoding_cfg.get("max_tokens", 1536)),
                stream=True,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                **request_kwargs,
            )
            for event in stream:
                delta = event.choices[0].delta.content if event.choices else None
                if delta:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - start_time) * 1000.0
                    chunks.append(delta)

            total_ms = (time.perf_counter() - start_time) * 1000.0
            if ttft_ms is not None:
                ttft_list_ms.append(ttft_ms)
            total_list_ms.append(total_ms)
            outputs.append(
                {
                    "doc_id": record.get("doc_id") or record.get("submission_id"),
                    "ground_truth": record["ground_truth"],
                    "raw_output": "".join(chunks),
                    "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
                    "total_ms": round(total_ms, 2),
                }
            )

    perf_summary = {
        "median_ttft_ms": round(statistics.median(ttft_list_ms), 2) if ttft_list_ms else None,
        "median_total_ms": round(statistics.median(total_list_ms), 2) if total_list_ms else None,
        "peak_vram_gb": vram_monitor.peak_gb,
        "use_json_grammar": bool(decoding_cfg.get("use_json_grammar", False)),
    }
    return outputs, perf_summary
