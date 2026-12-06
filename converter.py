"""在带 torch 的解释器里执行一次精度转换任务。

由 plugin.py 以 ``python converter.py --job job.json`` 启动，进度写进 job 里指定的
status.json，供插件页面轮询。

只支持 fp32 与 fp16 两个方向（双向）：

- fp32 -> fp16：浮点张量统一转 fp16，配置里打开 fp16_run / use_amp；
- fp16 -> fp32：浮点张量统一转 fp32，配置里关掉 fp16_run / use_amp。

其它规则：

- 源文件可以是原始 ``model.pth``，也可以是上次转换得到的 ``model_fp16.pth`` /
  ``model_fp32.pth``；输出名会先去掉旧的 ``_fp16`` / ``_fp32`` 后缀再拼目标精度，
  所以不会出现 ``model_fp16_fp32.pth``；
- 同步改写权重内嵌 config 与旁边的 config.json / config.yaml；
- 配置按文本行改写，保留原文件的换行符、注释、缩进与锚点；
- 先写 .tmp 再原子替换，转坏了还有 .bak。
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------- 多语言
# 语言由 plugin.py 启动时写进 job.json；缺省中文。这里只覆盖会显示在“查看进度”
# 里的阶段 / 原因 / 配置提示，异常类型名与 torch 报错原文保持不动。
_LANG = "zh"

_T: dict[str, dict[str, str]] = {
    "zh": {
        "stage.init": "初始化",
        "stage.reading": "正在读取{label}：{name}",
        "stage.converting": "正在转换{label}张量{suffix}",
        "stage.oom": "显卡显存不足，改回 CPU 转换",
        "stage.writing": "正在写入：{name}",
        "stage.import_fail": "导入 torch 失败",
        "stage.bad_target": "目标精度非法（只支持 fp32 / fp16）",
        "stage.processing": "torch {version}，开始处理（{device}）",
        "stage.syncing": "正在同步配置",
        "stage.done": "完成",
        "stage.started": "进程已启动",
        "stage.failed": "转换失败",
        "label.main": "主模型",
        "label.diff": "扩散模型",
        "label.extra": "附加权重",
        "device.target_nvidia": "NVIDIA（CUDA）",
        "device.target_amd": "AMD（ROCm）",
        "device.no_gpu": "设备选了 {target}，但当前 torch 用不了显卡（torch {version}）。装对应版本的 torch，或把设备改成“自动/CPU”。",
        "device.mismatch": "设备选的是 {target}，但当前 torch 是 {vendor} 版，版本不匹配。",
        "config.missing": "配置不存在，跳过",
        "config.bad_ext": "配置扩展名不认识，跳过",
        "config.no_fp16_run": "没有找到 fp16_run，加载前请手动确认它为 true",
        "config.already": "配置已是目标精度",
        "config.updated": "已更新（{changed}）",
        "file.missing": "文件不存在",
        "file.already_target": "文件名已带 _{target}，不会再转一遍",
    },
    "en": {
        "stage.init": "Initializing",
        "stage.reading": "Reading {label}: {name}",
        "stage.converting": "Converting {label} tensors{suffix}",
        "stage.oom": "GPU ran out of memory; falling back to CPU",
        "stage.writing": "Writing: {name}",
        "stage.import_fail": "Failed to import torch",
        "stage.bad_target": "Invalid target precision (only fp32 / fp16)",
        "stage.processing": "torch {version}, starting ({device})",
        "stage.syncing": "Syncing configs",
        "stage.done": "Done",
        "stage.started": "Process started",
        "stage.failed": "Conversion failed",
        "label.main": "main model",
        "label.diff": "diffusion model",
        "label.extra": "extra weights",
        "device.target_nvidia": "NVIDIA (CUDA)",
        "device.target_amd": "AMD (ROCm)",
        "device.no_gpu": "Device {target} was selected, but the current torch cannot use the GPU (torch {version}). Install the matching torch, or change the device to “Auto/CPU”.",
        "device.mismatch": "Device is set to {target}, but the current torch is a {vendor} build — versions do not match.",
        "config.missing": "Config does not exist; skipped",
        "config.bad_ext": "Unknown config extension; skipped",
        "config.no_fp16_run": "fp16_run was not found; confirm it is true before loading",
        "config.already": "Config is already at the target precision",
        "config.updated": "Updated ({changed})",
        "file.missing": "File does not exist",
        "file.already_target": "Filename already ends with _{target}; skipping",
    },
    "ja": {
        "stage.init": "初期化",
        "stage.reading": "{label}を読み込み中：{name}",
        "stage.converting": "{label}のテンソルを変換中{suffix}",
        "stage.oom": "GPU の VRAM が足りないため、CPU に戻して変換します",
        "stage.writing": "書き込み中：{name}",
        "stage.import_fail": "torch の import に失敗しました",
        "stage.bad_target": "ターゲット精度が不正です（fp32 / fp16 のみ対応）",
        "stage.processing": "torch {version}、変換を開始（{device}）",
        "stage.syncing": "設定を同期中",
        "stage.done": "完了",
        "stage.started": "プロセスを開始しました",
        "stage.failed": "変換に失敗しました",
        "label.main": "メインモデル",
        "label.diff": "拡散モデル",
        "label.extra": "その他の重み",
        "device.target_nvidia": "NVIDIA（CUDA）",
        "device.target_amd": "AMD（ROCm）",
        "device.no_gpu": "デバイスは {target} ですが、いまの torch では GPU が使えません（torch {version}）。対応する版の torch を入れるか、デバイスを「自動/CPU」にしてください。",
        "device.mismatch": "デバイスは {target} ですが、いまの torch は {vendor} 版で、版が一致しません。",
        "config.missing": "設定がありません。スキップします",
        "config.bad_ext": "設定の拡張子が不明です。スキップします",
        "config.no_fp16_run": "fp16_run が見つかりません。読み込む前に true であることを確認してください",
        "config.already": "設定はすでにターゲット精度です",
        "config.updated": "更新しました（{changed}）",
        "file.missing": "ファイルがありません",
        "file.already_target": "ファイル名にすでに _{target} が付いています。もう一度は変換しません",
    },
}


def _t(key: str, **kw: Any) -> str:
    table = _T.get(_LANG) or _T["zh"]
    text = table.get(key) or _T["zh"].get(key) or key
    return text.format(**kw) if kw else text

# ---------------------------------------------------------------- 状态文件


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Status:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, Any] = {}
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                self.data.update(existing)
        except (OSError, ValueError):
            pass
        self.data.update(
            {
                "state": "running",
                "percent": 0,
                "stage": _t("stage.init"),
                "started_at": self.data.get("started_at") or _now(),
                "files": self.data.get("files") or [],
            }
        )

    def update(self, **fields: Any) -> None:
        self.data.update(fields)
        self.data["updated_at"] = _now()
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, self.path)


# ---------------------------------------------------------------- 配置改写

_JSON_VALUE = r'true|false|null|"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?'
_PRECISION_SUFFIXES = ("_fp32", "_fp16")


def _config_value(key: str, target: str, write_dtype_keys: bool) -> Any:
    """返回要写入的值；None 表示这一项不改。"""
    if key in ("fp16_run", "cache_fp16", "use_amp"):
        return target == "fp16"
    if key in ("half_type", "amp_dtype"):
        # half_type / amp_dtype 只接受 fp16 / bf16；目标 fp32 时保持原样，
        # 免得写进非法值让加载器直接报错。
        if not write_dtype_keys or target != "fp16":
            return None
        return "fp16"
    return None


def _json_format(value: Any) -> str:
    if value is True:
        return "true"
    if value is False:
        return "false"
    return '"%s"' % value


def _yaml_format(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _patch_text(
    text: str, ext: str, target: str, write_dtype_keys: bool
) -> tuple[str, dict[str, int]]:
    applied: dict[str, int] = {}
    for key in ("fp16_run", "half_type", "amp_dtype", "cache_fp16", "use_amp"):
        value = _config_value(key, target, write_dtype_keys)
        if value is None:
            continue
        if ext == ".json":
            pattern = re.compile(r'("%s"\s*:\s*)(%s)' % (re.escape(key), _JSON_VALUE))
            text, count = pattern.subn(lambda m, v=value: m.group(1) + _json_format(v), text)
        else:
            # 兼容 CRLF：用前瞻吃掉行尾的 \r?$，替换时不把 \r 一起删掉；
            # 行尾注释与空白也都留在 group(3) 里。
            pattern = re.compile(
                r"(?m)^([ \t]*%s[ \t]*:[ \t]*)(\S+)([ \t]*(?:#[^\r\n]*)?)[ \t]*(?=\r?$)"
                % re.escape(key)
            )
            text, count = pattern.subn(lambda m, v=value: m.group(1) + _yaml_format(v) + m.group(3), text)
        applied[key] = count
    return text, applied


def _read_exact(path: Path) -> str:
    """读文本但不动换行符，写回时才不会把整个文件改成 CRLF。"""
    with path.open("r", encoding="utf-8", newline="") as handle:
        return handle.read()


def _write_exact(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def _patch_config(path_text: str, target: str, write_dtype_keys: bool, backup: bool) -> str:
    path = Path(path_text)
    if not path.is_file():
        return _t("config.missing")
    ext = path.suffix.lower()
    if ext not in (".json", ".yaml", ".yml"):
        return _t("config.bad_ext")

    original = _read_exact(path)
    updated, applied = _patch_text(original, ext, target, write_dtype_keys)

    if updated == original:
        if target == "fp16" and applied.get("fp16_run", 0) == 0:
            return _t("config.no_fp16_run")
        return _t("config.already")

    if backup:
        backup_path = path.with_suffix(path.suffix + ".bak")
        if not backup_path.exists():
            shutil.copy2(path, backup_path)

    temporary = path.with_suffix(path.suffix + ".tmp")
    _write_exact(temporary, updated)
    os.replace(temporary, path)

    changed = ", ".join(
        f"{key}={_config_value(key, target, write_dtype_keys)}"
        for key, count in applied.items()
        if count
    )
    return _t("config.updated", changed=changed)


# ---------------------------------------------------------------- 权重转换

_FLOAT_DTYPES = ("float16", "bfloat16", "float32", "float64")


def _split_precision(stem: str) -> tuple[str, str]:
    lowered = stem.lower()
    for suffix in _PRECISION_SUFFIXES:
        if lowered.endswith(suffix):
            return stem[: -len(suffix)], suffix[1:]
    return stem, ""


def _output_name(name: str, target: str) -> str:
    path = Path(name)
    base, _ = _split_precision(path.stem)
    return f"{base}_{target}{path.suffix}"


def _load_checkpoint(path: Path) -> Any:
    import torch

    kwargs: dict[str, Any] = {"map_location": "cpu"}
    try:
        if "weights_only" in inspect.signature(torch.load).parameters:
            # torch >= 1.13 才有这个参数；老版本传进去会 TypeError。
            kwargs["weights_only"] = False
    except (TypeError, ValueError):
        pass
    return torch.load(path, **kwargs)


def _collect_dtypes(node: Any, histogram: dict[str, int]) -> None:
    import torch

    if torch.is_tensor(node):
        name = str(node.dtype).replace("torch.", "")
        histogram[name] = histogram.get(name, 0) + 1
    elif isinstance(node, dict):
        for value in node.values():
            _collect_dtypes(value, histogram)
    elif isinstance(node, (list, tuple)):
        for value in node:
            _collect_dtypes(value, histogram)


def _resolve_device(mode: str, status: Status) -> str:
    """auto -> 有显卡就用；cpu 强制 CPU；nvidia/amd 要求对应版本的 torch。"""
    import torch

    mode = (mode or "auto").strip().lower()
    if mode == "cuda":
        mode = "nvidia"
    if mode == "cpu":
        status.update(device="cpu", vendor="")
        return "cpu"

    try:
        available = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        available = False

    version = getattr(torch, "version", None)
    hip = getattr(version, "hip", None) if version else None
    cuda = getattr(version, "cuda", None) if version else None
    vendor = "amd" if hip else ("nvidia" if cuda else "")

    if not available:
        if mode == "auto":
            status.update(device="cpu", vendor="")
            return "cpu"
        target = _t("device.target_nvidia") if mode == "nvidia" else _t("device.target_amd")
        raise RuntimeError(
            _t(
                "device.no_gpu",
                target=target,
                version=str(getattr(torch, "__version__", "?")),
            )
        )
    if mode in ("nvidia", "amd") and vendor and vendor != mode:
        target = "NVIDIA" if mode == "nvidia" else "AMD"
        raise RuntimeError(_t("device.mismatch", target=target, vendor=vendor))

    name = ""
    try:
        name = str(torch.cuda.get_device_name(0))
    except Exception:  # noqa: BLE001
        name = ""
    status.update(device="cuda", vendor=vendor, device_name=name)
    return "cuda:0"


def _to_cpu(obj: Any) -> Any:
    import torch

    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {key: _to_cpu(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(value) for value in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(value) for value in obj)
    return obj


def _convert(obj: Any, dtype: Any, stats: dict[str, int], device: str = "cpu") -> Any:
    import torch

    if torch.is_tensor(obj):
        if str(obj.dtype).replace("torch.", "") in _FLOAT_DTYPES and obj.dtype != dtype:
            stats["converted"] += 1
            tensor = obj if device == "cpu" else obj.to(device)
            return tensor.to(dtype)
        stats["kept"] += 1
        return obj
    if isinstance(obj, dict):
        return {key: _convert(value, dtype, stats, device) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_convert(value, dtype, stats, device) for value in obj]
    if isinstance(obj, tuple):
        return tuple(_convert(value, dtype, stats, device) for value in obj)
    return obj


def _patch_embedded_config(node: Any, target: str, write_dtype_keys: bool, applied: dict[str, int]) -> None:
    if isinstance(node, dict):
        for key, value in list(node.items()):
            if isinstance(key, str):
                new_value = _config_value(key, target, write_dtype_keys)
                if new_value is not None:
                    node[key] = new_value
                    applied[key] = applied.get(key, 0) + 1
            _patch_embedded_config(value, target, write_dtype_keys, applied)
    elif isinstance(node, list):
        for item in node:
            _patch_embedded_config(item, target, write_dtype_keys, applied)


def _convert_model(
    path_text: str,
    target: str,
    status: Status,
    span: tuple[int, int],
    label: str,
    write_dtype_keys: bool,
    device: str = "cpu",
) -> dict[str, Any]:
    import torch

    path = Path(path_text)
    if not path.is_file():
        return {"file": str(path), "source": str(path), "skipped": True, "reason": _t("file.missing")}

    output = path.with_name(_output_name(path.name, target))
    if output == path:
        return {
            "file": str(path),
            "source": str(path),
            "skipped": True,
            "reason": _t("file.already_target", target=target),
        }

    start, end = span
    status.update(percent=start, stage=_t("stage.reading", label=label, name=path.name))
    checkpoint = _load_checkpoint(path)

    histogram: dict[str, int] = {}
    _collect_dtypes(checkpoint, histogram)

    stats = {"converted": 0, "kept": 0}
    stage_suffix = "" if device == "cpu" else f"（{device}）"
    status.update(
        percent=min(start + max(1, (end - start) // 3), end - 2),
        stage=_t("stage.converting", label=label, suffix=stage_suffix),
    )
    try:
        converted = _convert(checkpoint, _DTYPES[target], stats, device)
    except RuntimeError as exc:
        if device == "cpu":
            raise
        status.update(stage=_t("stage.oom"), message=str(exc)[:160])
        stats = {"converted": 0, "kept": 0}
        converted = _convert(checkpoint, _DTYPES[target], stats, "cpu")
        device = "cpu"
    del checkpoint
    if device != "cpu":
        converted = _to_cpu(converted)

    applied: dict[str, int] = {}
    if isinstance(converted, dict) and isinstance(converted.get("config"), dict):
        _patch_embedded_config(converted["config"], target, write_dtype_keys, applied)

    status.update(percent=max(start, end - 2), stage=_t("stage.writing", name=output.name))
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(converted, temporary)
    os.replace(temporary, output)
    del converted

    return {
        "file": str(output),
        "source": str(path),
        "target": target,
        "source_dtypes": histogram,
        "converted": stats["converted"],
        "kept": stats["kept"],
        "embedded_config": applied,
        "size_mb": round(output.stat().st_size / 1024 / 1024, 1),
    }


_DTYPES: dict[str, Any] = {}


# ---------------------------------------------------------------- 主流程


def run(job: dict[str, Any], status: Status) -> int:
    global _DTYPES

    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        status.update(state="error", stage=_t("stage.import_fail"), message=str(exc), percent=0)
        return 2

    _DTYPES = {
        "fp32": torch.float32,
        "fp16": torch.float16,
    }
    target = str(job.get("target") or "fp32").strip().lower()
    if target not in _DTYPES:
        status.update(state="error", stage=_t("stage.bad_target"), message=target, percent=0)
        return 2

    write_dtype_keys = bool(job.get("write_dtype_keys", True))
    backup = bool(job.get("backup", True))
    device = _resolve_device(str(job.get("device") or "auto"), status)

    plan: list[tuple[str, str]] = []
    if job.get("main_model"):
        plan.append((_t("label.main"), job["main_model"]))
    if job.get("diff_model"):
        plan.append((_t("label.diff"), job["diff_model"]))
    for extra in job.get("extra_models") or []:
        plan.append((_t("label.extra"), extra))

    status.update(
        percent=3,
        stage=_t("stage.processing", version=torch.__version__, device=device),
        target=target,
        device=device,
    )

    results: list[dict[str, Any]] = []
    total = max(len(plan), 1)
    for index, (label, path_text) in enumerate(plan):
        start = 4 + (82 * index) // total
        end = 4 + (82 * (index + 1)) // total
        results.append(
            _convert_model(path_text, target, status, (start, end), label, write_dtype_keys, device)
        )

    status.update(percent=88, stage=_t("stage.syncing"))
    config_notes: list[str] = []
    for key in ("main_config", "diff_config"):
        if job.get(key):
            note = _patch_config(job[key], target, write_dtype_keys, backup)
            config_notes.append(f"{Path(job[key]).name}: {note}")

    status.update(
        percent=100,
        state="done",
        stage=_t("stage.done"),
        target=target,
        finished_at=_now(),
        files=results,
        configs=config_notes,
        message="",
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    global _LANG

    parser = argparse.ArgumentParser(description="XB-SVCB So-VITS 精度转换任务（fp32 / fp16）")
    parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)

    job_path = Path(args.job).resolve()
    job = json.loads(job_path.read_text(encoding="utf-8"))
    lang = str(job.get("lang") or "zh").strip().lower()
    _LANG = lang if lang in _T else "zh"
    status = Status(Path(job["status_path"]))

    status.update(pid=os.getpid(), state="running", percent=1, stage=_t("stage.started"))
    try:
        return run(job, status)
    except Exception as exc:  # noqa: BLE001 - 必须把失败写回状态文件
        traceback.print_exc()
        status.update(
            state="error",
            stage=_t("stage.failed"),
            message=f"{type(exc).__name__}: {exc}",
            finished_at=_now(),
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
