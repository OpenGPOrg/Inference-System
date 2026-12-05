#!/usr/bin/env python3
"""
Reusable multi-backend LLM inference benchmark script for OpenGP.

Compares:
  1. opengp    (Inference-System: ./build/opengp_infer)
  2. llama_cpp (../others/llama_cpp/build/bin/llama-completion)
  3. mesh_llm  (../others/mesh-llm/target/release/mesh-llm via --local-model-only)

Measures Prefill (prompt processing, tok/s), Decode (token generation, tok/s),
and wall-clock latency on CPU (extensible to other devices).

No external Python packages required (stdlib only).
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
INFERENCE_SYSTEM_DIR = SCRIPT_DIR.parent
WORKSPACE_ROOT = INFERENCE_SYSTEM_DIR.parent

DEFAULT_MODEL = INFERENCE_SYSTEM_DIR / "models" / "Qwen3-4B-Q4_K_M.gguf"
DEFAULT_OPENGP_BIN = INFERENCE_SYSTEM_DIR / "build" / "opengp_infer"
DEFAULT_LLAMA_CPP_BIN = WORKSPACE_ROOT / "others" / "llama_cpp" / "build" / "bin" / "llama-completion"
DEFAULT_MESH_LLM_BIN = WORKSPACE_ROOT / "others" / "mesh-llm" / "target" / "release" / "mesh-llm"

DEFAULT_PROMPT = (
    "Explain in detail how transformer neural networks process text from raw input strings "
    "through tokenization, embeddings, positional encoding, multi-head self-attention, "
    "key-value caching, feed-forward networks, residual connections, RMS normalization, "
    "and autoregressive token sampling. Please write a clear and concise technical summary "
    "covering each stage and how memory bandwidth affects prefill versus decode latency "
    "on multi-core CPUs."
)

SUPPORTED_DEVICES = {
    "opengp": {"cpu", "gpu", "auto"},
    "llama_cpp": {"cpu", "gpu", "auto"},
    "mesh_llm": {"cpu", "gpu", "auto"},
}


def detect_gpu_flavor() -> str:
    if platform.system() == "Darwin":
        return "metal"
    if shutil.which("nvidia-smi") or shutil.which("nvcc"):
        return "cuda"
    if shutil.which("rocm-smi") or shutil.which("rocminfo") or shutil.which("hipcc"):
        return "rocm"
    return "vulkan"


def resolve_mesh_flavor(args: argparse.Namespace) -> str | None:
    if args.device == "cpu":
        return "cpu"
    if args.device == "gpu":
        return detect_gpu_flavor() if args.gpu_flavor == "auto" else args.gpu_flavor
    return None if args.gpu_flavor == "auto" else args.gpu_flavor


def prompt_for_iteration(prompt: str, iteration: int, bust_prefix_cache: bool) -> str:
    if not bust_prefix_cache:
        return prompt
    return f"[bench-run-{iteration:04d}] {prompt}"


@dataclass
class RunResult:
    iteration: int
    prompt_tokens: int
    generated_tokens: int
    prefill_ms: float
    prefill_tps: float
    decode_ms: float
    decode_tps: float
    wall_ms: float
    notes: str = ""


@dataclass
class BackendSummary:
    backend: str
    status: str  # "ok", "skipped", "error"
    reason: str = ""
    runs: list[RunResult] = field(default_factory=list)
    avg_prefill_tps: float = 0.0
    std_prefill_tps: float = 0.0
    avg_decode_tps: float = 0.0
    std_decode_tps: float = 0.0
    avg_prefill_ms: float = 0.0
    avg_decode_ms: float = 0.0
    avg_wall_ms: float = 0.0
    prompt_tokens: int = 0
    generated_tokens: int = 0


def detect_hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "arch": platform.machine(),
        "logical_cpus": os.cpu_count() or 1,
        "cpu_model": platform.processor() or "unknown",
        "gpus": [],
    }
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0:
                info["gpus"] = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        except Exception:
            pass
    return info


def summarize_runs(backend: str, runs: list[RunResult]) -> BackendSummary:
    if not runs:
        return BackendSummary(backend=backend, status="error", reason="No successful iterations")

    prefill_tps = [r.prefill_tps for r in runs]
    decode_tps = [r.decode_tps for r in runs]
    return BackendSummary(
        backend=backend,
        status="ok",
        runs=runs,
        avg_prefill_tps=statistics.mean(prefill_tps),
        std_prefill_tps=statistics.stdev(prefill_tps) if len(prefill_tps) > 1 else 0.0,
        avg_decode_tps=statistics.mean(decode_tps),
        std_decode_tps=statistics.stdev(decode_tps) if len(decode_tps) > 1 else 0.0,
        avg_prefill_ms=statistics.mean(r.prefill_ms for r in runs),
        avg_decode_ms=statistics.mean(r.decode_ms for r in runs),
        avg_wall_ms=statistics.mean(r.wall_ms for r in runs),
        prompt_tokens=runs[-1].prompt_tokens,
        generated_tokens=runs[-1].generated_tokens,
    )


def benchmark_opengp(args: argparse.Namespace) -> BackendSummary:
    binary = Path(args.opengp_bin)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        return BackendSummary(
            backend="opengp",
            status="skipped",
            reason=f"Binary not found: {binary} (build with: make -C {INFERENCE_SYSTEM_DIR})",
        )

    base_cmd = [
        str(binary),
        "--model", str(args.model),
        "--max-tokens", str(args.max_tokens),
        "--ctx-size", str(args.ctx_size),
        "--kv-precision", args.kv_precision,
        "--temp", "0",
        "--device", args.device,
        "--lm-head", args.device,
    ]
    if args.threads > 0:
        base_cmd.extend(["--threads", str(args.threads)])
    if args.gpu_id is not None and args.device != "cpu":
        base_cmd.extend(["--gpu-id", str(args.gpu_id)])

    env = os.environ.copy()
    if args.device == "cpu":
        env["OPENGP_DISABLE_VULKAN"] = "1"

    prefill_re = re.compile(
        r"^\[Stats\]\s+Prefill\s*:\s*(\d+)\s+tokens\s+in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+tok/s\)",
        re.MULTILINE,
    )
    decode_re = re.compile(
        r"^\[Stats\]\s+Decode\s*:\s*(\d+)\s+tokens\s+in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+tok/s\)",
        re.MULTILINE,
    )

    print(f"\n>>> Benchmarking OpenGP ({binary} --device {args.device})")
    for w in range(args.warmup):
        print(f"  [Warmup {w + 1}/{args.warmup}] running...", flush=True)
        warmup_cmd = [
            str(binary),
            "--model", str(args.model),
            "--prompt", "Hello",
            "--max-tokens", "4",
            "--ctx-size", str(args.ctx_size),
            "--kv-precision", args.kv_precision,
            "--temp", "0",
            "--device", args.device,
            "--lm-head", args.device,
        ]
        if args.threads > 0:
            warmup_cmd.extend(["--threads", str(args.threads)])
        if args.gpu_id is not None and args.device != "cpu":
            warmup_cmd.extend(["--gpu-id", str(args.gpu_id)])
        subprocess.run(warmup_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    runs: list[RunResult] = []
    for i in range(1, args.iterations + 1):
        print(f"  [Run {i}/{args.iterations}] ", end="", flush=True)
        iter_prompt = prompt_for_iteration(args.prompt, i, not args.allow_prefix_cache)
        cmd = base_cmd + ["--prompt", iter_prompt]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        output = proc.stdout or ""

        pm = prefill_re.search(output)
        dm = decode_re.search(output)
        if proc.returncode != 0 or not pm or not dm:
            print(f"FAILED (exit={proc.returncode})")
            if args.verbose:
                print(output[-1200:])
            continue

        p_toks, p_ms, p_tps = int(pm.group(1)), float(pm.group(2)), float(pm.group(3))
        d_toks, d_ms, d_tps = int(dm.group(1)), float(dm.group(2)), float(dm.group(3))
        print(
            f"Prefill: {p_tps:6.2f} tok/s ({p_toks} tok, {p_ms:.1f} ms) | "
            f"Decode: {d_tps:5.2f} tok/s ({d_toks} tok, {d_ms:.1f} ms) | Wall: {wall_ms / 1000:.2f}s"
        )
        runs.append(
            RunResult(
                iteration=i,
                prompt_tokens=p_toks,
                generated_tokens=d_toks,
                prefill_ms=p_ms,
                prefill_tps=p_tps,
                decode_ms=d_ms,
                decode_tps=d_tps,
                wall_ms=wall_ms,
            )
        )

    return summarize_runs("opengp", runs)


def benchmark_llama_cpp(args: argparse.Namespace) -> BackendSummary:
    binary = Path(args.llama_cpp_bin)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        return BackendSummary(
            backend="llama_cpp",
            status="skipped",
            reason=(
                f"Binary not found: {binary} (build with: cmake -S {WORKSPACE_ROOT}/others/llama_cpp "
                f"-B {WORKSPACE_ROOT}/others/llama_cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON && "
                f"cmake --build {WORKSPACE_ROOT}/others/llama_cpp/build --target llama-completion)"
            ),
        )

    base_cmd = [
        str(binary),
        "-m", str(args.model),
        "-c", str(args.ctx_size),
        "--temp", "0",
        "--perf",
        "--no-display-prompt",
        "--jinja",
        "--single-turn",
    ]
    env = os.environ.copy()
    if args.device == "cpu":
        base_cmd.extend(["-ngl", "0", "--device", "none"])
    else:
        ngl = args.gpu_layers if args.gpu_layers is not None else 999
        base_cmd.extend(["-ngl", str(ngl)])
        if args.gpu_id is not None:
            base_cmd.extend(["-mg", str(args.gpu_id)])
            env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
            env["HIP_VISIBLE_DEVICES"] = str(args.gpu_id)
    if args.kv_precision != "f16":
        base_cmd.extend(["-ctk", args.kv_precision, "-ctv", args.kv_precision])
    if args.threads > 0:
        base_cmd.extend(["-t", str(args.threads), "-tb", str(args.threads)])

    prefill_re = re.compile(
        r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens\s*\([^,]+,\s*([0-9.]+)\s*tokens per second\)"
    )
    decode_re = re.compile(
        r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*runs\s*\([^,]+,\s*([0-9.]+)\s*tokens per second\)"
    )

    print(f"\n>>> Benchmarking llama.cpp ({binary}, device={args.device})")
    for w in range(args.warmup):
        print(f"  [Warmup {w + 1}/{args.warmup}] running...", flush=True)
        subprocess.run(
            base_cmd + ["-p", "Hello", "-n", "4"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    runs: list[RunResult] = []
    for i in range(1, args.iterations + 1):
        print(f"  [Run {i}/{args.iterations}] ", end="", flush=True)
        iter_prompt = prompt_for_iteration(args.prompt, i, not args.allow_prefix_cache)
        cmd = base_cmd + ["-p", iter_prompt, "-n", str(args.max_tokens)]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        output = proc.stdout or ""

        pm = prefill_re.search(output)
        dm = decode_re.search(output)
        if proc.returncode != 0 or not pm or not dm:
            print(f"FAILED (exit={proc.returncode})")
            if args.verbose:
                print(output[-1200:])
            continue

        p_ms, p_toks, p_tps = float(pm.group(1)), int(pm.group(2)), float(pm.group(3))
        d_ms, d_toks, d_tps = float(dm.group(1)), int(dm.group(2)), float(dm.group(3))
        print(
            f"Prefill: {p_tps:6.2f} tok/s ({p_toks} tok, {p_ms:.1f} ms) | "
            f"Decode: {d_tps:5.2f} tok/s ({d_toks} tok, {d_ms:.1f} ms) | Wall: {wall_ms / 1000:.2f}s"
        )
        runs.append(
            RunResult(
                iteration=i,
                prompt_tokens=p_toks,
                generated_tokens=d_toks,
                prefill_ms=p_ms,
                prefill_tps=p_tps,
                decode_ms=d_ms,
                decode_tps=d_tps,
                wall_ms=wall_ms,
            )
        )

    return summarize_runs("llama_cpp", runs)


def _wait_for_http_model(host: str, port: int, timeout_s: float, proc: subprocess.Popen[str]) -> str | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=2.0)
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            conn.close()
            if resp.status == 200:
                data = json.loads(body)
                models = data.get("data") or []
                if models and isinstance(models[0], dict) and models[0].get("id"):
                    return str(models[0]["id"])
        except Exception:
            pass
        time.sleep(0.5)
    return None


def _stream_chat_completion(
    host: str,
    port: int,
    model_id: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float = 300.0,
) -> RunResult:
    payload = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")

    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    t_start = time.perf_counter()
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    resp = conn.getresponse()
    if resp.status != 200:
        err_body = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err_body[:400]}")

    t_first_token: float | None = None
    chunk_tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
    timings: dict[str, Any] = {}

    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            obj = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        if isinstance(obj.get("timings"), dict):
            timings = obj["timings"]
        usage = obj.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                prompt_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                completion_tokens = int(usage["completion_tokens"])

        choices = obj.get("choices") or []
        if choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta") or {}
            text_piece = delta.get("content") or delta.get("reasoning_content") or ""
            if text_piece:
                if t_first_token is None:
                    t_first_token = time.perf_counter()
                chunk_tokens += 1

    t_end = time.perf_counter()
    conn.close()

    wall_ms = (t_end - t_start) * 1000.0
    if completion_tokens <= 0:
        completion_tokens = chunk_tokens

    notes = "sse-timing"
    if timings.get("prompt_per_second") and timings.get("predicted_per_second"):
        prefill_ms = float(timings.get("prompt_ms", 0.0))
        prefill_tps = float(timings["prompt_per_second"])
        decode_ms = float(timings.get("predicted_ms", 0.0))
        decode_tps = float(timings["predicted_per_second"])
        if timings.get("prompt_n"):
            prompt_tokens = int(timings["prompt_n"])
        if timings.get("predicted_n"):
            completion_tokens = int(timings["predicted_n"])
        notes = "server-timings"
    else:
        if t_first_token is None:
            t_first_token = t_end
        prefill_s = max(t_first_token - t_start, 1e-6)
        decode_s = max(t_end - t_first_token, 1e-6)
        prefill_ms = prefill_s * 1000.0
        decode_ms = decode_s * 1000.0
        prefill_tps = (prompt_tokens / prefill_s) if prompt_tokens > 0 else 0.0
        decode_toks_after_first = max(completion_tokens - 1, 1)
        decode_tps = decode_toks_after_first / decode_s if completion_tokens > 1 else (completion_tokens / prefill_s)

    return RunResult(
        iteration=0,
        prompt_tokens=prompt_tokens,
        generated_tokens=completion_tokens,
        prefill_ms=prefill_ms,
        prefill_tps=prefill_tps,
        decode_ms=decode_ms,
        decode_tps=decode_tps,
        wall_ms=wall_ms,
        notes=notes,
    )


def benchmark_mesh_llm(args: argparse.Namespace) -> BackendSummary:
    binary = Path(args.mesh_llm_bin)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        return BackendSummary(
            backend="mesh_llm",
            status="skipped",
            reason=(
                f"Binary not found: {binary} (build Skippy CPU runtime + mesh-llm host in "
                f"{WORKSPACE_ROOT}/others/mesh-llm)"
            ),
        )

    abs_model = Path(args.model).resolve()
    flavor = resolve_mesh_flavor(args)
    cmd = [
        str(binary),
        "serve",
        "--local-model-only",
        "--gguf", str(abs_model),
        "--port", str(args.mesh_port),
    ]
    if flavor:
        cmd.extend(["--llama-flavor", flavor])

    env = os.environ.copy()
    if args.gpu_id is not None and args.device != "cpu":
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
        env["HIP_VISIBLE_DEVICES"] = str(args.gpu_id)

    flavor_label = flavor or "auto"
    print(f"\n>>> Benchmarking mesh-llm ({binary} --local-model-only --llama-flavor {flavor_label})")
    print(f"  [*] Starting local server on 127.0.0.1:{args.mesh_port}...", flush=True)

    log_path = Path(f"/tmp/mesh_llm_bench_{os.getpid()}.log")
    log_fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )

    try:
        model_id = _wait_for_http_model("127.0.0.1", args.mesh_port, timeout_s=120.0, proc=proc)
        if not model_id:
            log_fh.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            return BackendSummary(
                backend="mesh_llm",
                status="error",
                reason=f"Server failed to become ready (exit={proc.poll()}). Log tail:\n{tail}",
            )
        print(f"  [*] Server ready (model_id={model_id})", flush=True)

        for w in range(args.warmup):
            print(f"  [Warmup {w + 1}/{args.warmup}] running...", flush=True)
            try:
                _stream_chat_completion("127.0.0.1", args.mesh_port, model_id, "Hello", 4)
            except Exception as exc:
                print(f"    warmup warning: {exc}")

        runs: list[RunResult] = []
        for i in range(1, args.iterations + 1):
            print(f"  [Run {i}/{args.iterations}] ", end="", flush=True)
            iter_prompt = prompt_for_iteration(args.prompt, i, not args.allow_prefix_cache)
            try:
                res = _stream_chat_completion(
                    "127.0.0.1", args.mesh_port, model_id, iter_prompt, args.max_tokens
                )
                res.iteration = i
                print(
                    f"Prefill: {res.prefill_tps:6.2f} tok/s ({res.prompt_tokens} tok, {res.prefill_ms:.1f} ms) | "
                    f"Decode: {res.decode_tps:5.2f} tok/s ({res.generated_tokens} tok, {res.decode_ms:.1f} ms) | "
                    f"Wall: {res.wall_ms / 1000:.2f}s [{res.notes}]"
                )
                runs.append(res)
            except Exception as exc:
                print(f"FAILED ({exc})")

        return summarize_runs("mesh_llm", runs)
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        log_fh.close()
        if not args.verbose:
            try:
                log_path.unlink(missing_ok=True)
            except OSError:
                pass


def print_summary(summaries: list[BackendSummary], args: argparse.Namespace, hw_info: dict[str, Any]) -> None:
    print("\n" + "=" * 88)
    print("                      INFERENCE BACKEND BENCHMARK SUMMARY")
    print("=" * 88)
    print(f"CPU         : {hw_info['cpu_model']} ({hw_info['logical_cpus']} logical CPUs)")
    if hw_info.get("gpus"):
        print(f"GPU(s)      : {'; '.join(hw_info['gpus'])}")
    print(f"Model       : {args.model}")
    device_desc = args.device
    if args.device != "cpu":
        flavor = detect_gpu_flavor() if args.gpu_flavor == "auto" else args.gpu_flavor
        ngl = args.gpu_layers if args.gpu_layers is not None else 999
        device_desc += f" (flavor={flavor}, ngl={ngl}" + (f", gpu_id={args.gpu_id}" if args.gpu_id is not None else "") + ")"
    print(f"Device      : {device_desc} | Threads: {'auto' if args.threads == 0 else args.threads}")
    print(
        f"Config      : ctx={args.ctx_size}, kv={args.kv_precision}, max_tokens={args.max_tokens}, "
        f"iterations={args.iterations}, warmup={args.warmup}"
    )
    print("-" * 88)
    print(f"{'Backend':<14} | {'Status':<8} | {'Prefill (tok/s)':<18} | {'Decode (tok/s)':<18} | {'Avg Wall (s)':<12}")
    print("-" * 88)

    opengp_summary = next((s for s in summaries if s.backend == "opengp" and s.status == "ok"), None)

    for s in summaries:
        if s.status != "ok":
            print(f"{s.backend:<14} | {s.status:<8} | {'-':<18} | {'-':<18} | {'-':<12}")
            if s.reason:
                print(f"  -> {s.reason}")
            continue
        p_str = f"{s.avg_prefill_tps:6.2f} +/- {s.std_prefill_tps:4.2f}"
        d_str = f"{s.avg_decode_tps:6.2f} +/- {s.std_decode_tps:4.2f}"
        w_str = f"{s.avg_wall_ms / 1000.0:6.2f}s"
        print(f"{s.backend:<14} | {'OK':<8} | {p_str:<18} | {d_str:<18} | {w_str:<12}")

    if opengp_summary:
        print("-" * 88)
        print("Relative to OpenGP (ratio > 1.0x means competitor is faster; < 1.0x means OpenGP is faster):")
        for s in summaries:
            if s.backend == "opengp" or s.status != "ok":
                continue
            p_ratio = (s.avg_prefill_tps / opengp_summary.avg_prefill_tps) if opengp_summary.avg_prefill_tps > 0 else 0.0
            d_ratio = (s.avg_decode_tps / opengp_summary.avg_decode_tps) if opengp_summary.avg_decode_tps > 0 else 0.0
            print(f"  {s.backend:<12} / opengp : Prefill {p_ratio:.2f}x | Decode {d_ratio:.2f}x")
    print("=" * 88)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark OpenGP against llama.cpp and mesh-llm on the same GGUF model."
    )
    parser.add_argument("-m", "--model", type=Path, default=DEFAULT_MODEL, help="Path to GGUF model file")
    parser.add_argument(
        "-b", "--backends",
        default="opengp,llama_cpp,mesh_llm",
        help="Comma-separated backends to benchmark (opengp,llama_cpp,mesh_llm)",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu", "auto"], help="Target execution device")
    parser.add_argument(
        "--gpu-flavor",
        default="auto",
        choices=["auto", "cuda", "vulkan", "rocm", "metal"],
        help="GPU runtime flavor for mesh-llm when --device gpu (default: auto-detect)",
    )
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=None,
        help="Number of GPU layers (-ngl) for llama.cpp when --device gpu/auto (default: 999)",
    )
    parser.add_argument("--gpu-id", type=int, default=None, help="GPU device index (sets --gpu-id / CUDA_VISIBLE_DEVICES)")
    parser.add_argument(
        "--kv-precision",
        default="f16",
        choices=["f16", "f32", "q8_0", "q4_0"],
        help="KV cache precision for OpenGP and llama.cpp (default: f16)",
    )
    parser.add_argument("-n", "--iterations", type=int, default=3, help="Measured iterations per backend")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup iterations per backend")
    parser.add_argument("-t", "--max-tokens", type=int, default=32, help="Tokens to generate per iteration")
    parser.add_argument("-c", "--ctx-size", type=int, default=512, help="Context window size")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = backend auto-detect)")
    parser.add_argument("-p", "--prompt", default=DEFAULT_PROMPT, help="Prompt text")
    parser.add_argument("--opengp-bin", type=Path, default=DEFAULT_OPENGP_BIN, help="Path to opengp_infer")
    parser.add_argument("--llama-cpp-bin", type=Path, default=DEFAULT_LLAMA_CPP_BIN, help="Path to llama-completion")
    parser.add_argument("--mesh-llm-bin", type=Path, default=DEFAULT_MESH_LLM_BIN, help="Path to mesh-llm")
    parser.add_argument("--mesh-port", type=int, default=19337, help="Port for local mesh-llm server")
    parser.add_argument(
        "--allow-prefix-cache",
        action="store_true",
        help="Reuse identical prompt across runs (allows persistent servers like mesh-llm to hit KV prefix cache)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output file path")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print failure details and keep server logs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model.is_file():
        print(f"[-] Error: Model file not found: {args.model}", file=sys.stderr)
        return 1

    hw_info = detect_hardware_info()
    requested = [b.strip() for b in args.backends.split(",") if b.strip()]
    runners = {
        "opengp": benchmark_opengp,
        "llama_cpp": benchmark_llama_cpp,
        "mesh_llm": benchmark_mesh_llm,
    }

    summaries: list[BackendSummary] = []
    for name in requested:
        if name not in runners:
            print(f"[!] Unknown backend '{name}', skipping.", file=sys.stderr)
            continue
        if args.device not in SUPPORTED_DEVICES.get(name, set()):
            summaries.append(
                BackendSummary(
                    backend=name,
                    status="skipped",
                    reason=f"Device '{args.device}' is not configured/supported for {name}",
                )
            )
            continue
        summaries.append(runners[name](args))

    print_summary(summaries, args, hw_info)

    if args.json_out:
        payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hardware_info": hw_info,
            "config": {
                "model": str(args.model),
                "device": args.device,
                "gpu_flavor": args.gpu_flavor,
                "gpu_layers": args.gpu_layers,
                "gpu_id": args.gpu_id,
                "kv_precision": args.kv_precision,
                "allow_prefix_cache": args.allow_prefix_cache,
                "iterations": args.iterations,
                "warmup": args.warmup,
                "max_tokens": args.max_tokens,
                "ctx_size": args.ctx_size,
                "threads": args.threads,
                "prompt": args.prompt,
            },
            "results": [asdict(s) for s in summaries],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[*] Saved JSON report to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
