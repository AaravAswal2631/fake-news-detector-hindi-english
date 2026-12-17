"""Stage 0 check: are the libraries, GPU and both language models really working?

Run with:  python -m fnd.check_env
Saves the results to reports/environment.json.
"""

from __future__ import annotations

import json
import platform
import re
import sys
import time
from importlib.metadata import version
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fnd.config import PROJECT_ROOT, load_config, project_path, set_seed

SAMPLES = [
    "नमक और नींबू से कोरोना वायरस ठीक हो जाता है।",
    "The finance minister presented the annual budget in Parliament today.",
    "Yeh video puri tarah se farzi hai, isse share mat karo.",
]
WARMUP_STEPS = 3
TIMED_STEPS = 20


def pinned_versions() -> dict[str, str]:
    """Return {package: version} read from requirements.txt."""
    text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    return dict(re.findall(r"^([A-Za-z0-9_-]+)==(\S+)", text, flags=re.MULTILINE))


def check_versions() -> dict[str, str]:
    """Return installed versions; raise if any differs from requirements.txt."""
    installed = {name: version(name) for name in pinned_versions()}
    wrong = {n: (installed[n], want) for n, want in pinned_versions().items() if installed[n] != want}
    if wrong:
        raise RuntimeError(f"Version mismatch (installed, expected): {wrong}")
    return installed


def check_model(key: str, device: torch.device) -> dict[str, Any]:
    """Load one model and time real training steps on `device`.

    The texts and labels are dummies: this measures speed and memory, not accuracy.
    """
    cfg = load_config()
    spec, train_cfg = cfg["transformers"][key], cfg["training"]
    tokenizer = AutoTokenizer.from_pretrained(spec["name"], revision=spec["revision"])

    unknown = {
        text: tokenizer(text)["input_ids"].count(tokenizer.unk_token_id) for text in SAMPLES
    }
    if any(unknown.values()):
        raise RuntimeError(f"{key}: tokenizer cannot read some words: {unknown}")

    model = AutoModelForSequenceClassification.from_pretrained(
        spec["name"], revision=spec["revision"], num_labels=2, dtype=torch.float32
    ).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    size = train_cfg["batch_size"]
    texts = [SAMPLES[i % len(SAMPLES)] for i in range(size)]
    batch = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=train_cfg["max_length"],
        return_tensors="pt",
    ).to(device)
    labels = torch.tensor([i % 2 for i in range(size)], device=device)

    use_gpu = device.type == "cuda"
    if use_gpu:
        torch.cuda.reset_peak_memory_stats()
    start = 0.0
    for step in range(WARMUP_STEPS + TIMED_STEPS):
        if step == WARMUP_STEPS:
            if use_gpu:
                torch.cuda.synchronize()  # wait for the GPU, so timing is honest
            start = time.perf_counter()
        # Mixed precision: half-size numbers where safe = faster and less memory.
        with torch.autocast(device.type, dtype=torch.bfloat16):
            loss = model(**batch, labels=labels).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    if use_gpu:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    if not torch.isfinite(loss):
        raise RuntimeError(f"{key}: loss is not a finite number")
    result = {
        "model": spec["name"],
        "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "tokens_in_hindi_sample": len(tokenizer(SAMPLES[0])["input_ids"]),
        "training_texts_per_second": round(TIMED_STEPS * size / seconds, 1),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2) if use_gpu else None,
    }
    del model, optimizer, batch, labels, loss
    if use_gpu:
        torch.cuda.empty_cache()
    return result


def main() -> None:
    """Run every check, print a summary and save it."""
    sys.stdout.reconfigure(encoding="utf-8")  # lets Windows consoles print Hindi
    set_seed()
    report: dict[str, Any] = {"python": platform.python_version(), "packages": check_versions()}
    print(f"[OK] Python {report['python']}, all {len(report['packages'])} pinned packages match")

    has_gpu = torch.cuda.is_available()
    device = torch.device("cuda" if has_gpu else "cpu")
    if has_gpu:
        gpu = torch.cuda.get_device_properties(0)
        report["gpu"] = {"name": gpu.name, "memory_gb": round(gpu.total_memory / 1024**3, 1), "cuda": torch.version.cuda}
        print(f"[OK] GPU: {gpu.name}, {report['gpu']['memory_gb']} GB, CUDA {torch.version.cuda}")
    else:
        report["gpu"] = None
        print("[!!] No GPU found: use the Colab/Kaggle notebook for transformer training")

    report["models"] = {}
    for key in load_config()["transformers"]:
        result = check_model(key, device)
        report["models"][key] = result
        print(
            f"[OK] {key}: {result['parameters_millions']}M parameters, "
            f"{result['training_texts_per_second']} texts/s training, "
            f"peak GPU memory {result['peak_gpu_memory_gb']} GB"
        )

    out = project_path("reports") / "environment.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
