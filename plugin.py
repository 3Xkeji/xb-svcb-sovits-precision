"""So-VITS-SVC 模型精度转换 · XB-SVCB 插件后端。

宿主 Worker 只提供标准库，``import torch`` 会失败；真正的权重转换交给一个独立
进程：插件负责找到带 torch 的解释器，用同目录的 ``converter.py`` 在后台运行，
再通过数据目录里的 ``status.json`` 汇报进度。

只做 fp32 与 fp16 两个方向的双向转换：

- fp32 -> fp16：省显存；
- fp16 -> fp32：换回高精度。

源文件既可以是原始的 ``model.pth`` / ``diff_model.pt``，也可以是上一次转换得到的
``model_fp16.pth`` / ``model_fp32.pth``。输出名会先去掉旧的 ``_fp16`` / ``_fp32``
后缀，所以不会出现 ``model_fp16_fp32.pth`` 这种叠加名，也不会把源文件当成输出
原地覆盖。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from xb_svcb_plugin import Plugin, PluginContext

PLUGIN_ID = "com.xbsvcb.sovits-precision"
plugin = Plugin(PLUGIN_ID)

# 只保留 fp32 / fp16 两个方向；bf16 已移除。
TARGETS = ("fp32", "fp16")
PRECISION_SUFFIXES = ("_fp32", "_fp16")

_MAIN_NAMES = ("model.pth", "G.pth", "g.pth", "generator.pth")
_DIFF_NAMES = ("diff_model.pt", "diffusion_model.pt", "diffusion.pt", "diff.pth")
_CONFIG_NAMES = ("config.json", "config.yaml", "config.yml")
_DIFF_CONFIG_NAMES = ("diff_config.yaml", "config_diff.yaml", "diffusion.yaml", "diff_config.json")
_EXTRA_GLOBS = ("kmeans*.pt", "kmeans*.pth", "cluster*.pt", "cluster*.pth")
_SKIP_HINTS = ("discriminator", "optimizer", "feature", "index")
_DISCRIMINATOR_PREFIXES = ("d_", "d.", "disc", "discriminator")

_JOB_ID = re.compile(r"^\d{8}-\d{6}$")

_STATE_LABELS = {
    "zh": {
        "queued": "排队中",
        "running": "运行中",
        "done": "已完成",
        "error": "失败",
        "cancelled": "已取消",
    },
    "en": {
        "queued": "Queued",
        "running": "Running",
        "done": "Done",
        "error": "Failed",
        "cancelled": "Cancelled",
    },
    "ja": {
        "queued": "待機中",
        "running": "変換中",
        "done": "完了",
        "error": "失敗",
        "cancelled": "キャンセル済み",
    },
}

_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
_DETACHED = (
    subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    if os.name == "nt"
    else 0
)

_PROBE_CODE = (
    "import json, sys\n"
    "info = {'python': sys.version.split()[0], 'executable': sys.executable}\n"
    "import torch\n"
    "info['torch'] = torch.__version__\n"
    "print(json.dumps(info, ensure_ascii=False))\n"
)


# --------------------------------------------------------------------- 多语言

LANGS = ("zh", "en", "ja")


def _lang(values: dict[str, Any], ctx: PluginContext) -> str:
    """values.lang → ctx.config["lang"] → "zh"。"""
    lang = str((values or {}).get("lang") or "").strip().lower()
    if lang not in LANGS:
        lang = str(ctx.config.get("lang") or "zh").strip().lower()
    if lang not in LANGS:
        lang = "zh"
    ctx.config["lang"] = lang
    return lang


_MSG: dict[str, dict[str, str]] = {
    "zh": {
        # ---- ui：插件 / 页面 ----
        "plugin.name": "So-VITS 模型精度转换",
        "plugin.description": "在 fp32 与 fp16 之间双向切换 So-VITS-SVC 的 model.pth、diff_model.pt 与配置文件，后台运行，可查询进度。用法：①填模型目录 ②选目标精度 ③环境自检 ④开始转换 ⑤查看进度。",
        "page.title": "模型精度转换",
        "page.description": "用法：①填模型目录 ②选目标精度（fp16 省显存 / fp32 高精度）③选计算设备（CPU / N 卡 / A 卡）④点环境自检 ⑤点开始转换 ⑥点查看进度。源文件可以是 model.pth，也可以是上次转出的 *_fp16 / *_fp32；配置会一起改写。",
        # ---- ui：字段 ----
        "field.model_dir.label": "模型目录",
        "field.model_dir.help": "目录中放 model.pth、diff_model.pt、config.json、config.yaml；已转换过的 model_fp16.pth / model_fp32.pth 也能作为源文件",
        "field.model_dir.placeholder": "G:\\So-VITS-SVC_天童爱丽丝",
        "field.target.label": "目标精度",
        "field.target.help": "只支持 fp32 与 fp16 双向互转；已有 *_fp16 / *_fp32 文件也会被当成源文件",
        "field.device.label": "计算设备",
        "field.device.help": "转 dtype 主要受磁盘读写限制，GPU 不会更快；需要解释器里是对应版本的 torch，显存不足会自动退回 CPU",
        "field.interpreter.label": "Python 解释器（可选）",
        "field.interpreter.help": "必须能 import torch，例如 G:\\XB-SVCB\\.venv-svc\\Scripts\\python.exe",
        "field.interpreter.placeholder": "留空自动检测",
        "field.backup.label": "改写配置前备份 .bak",
        "field.backup.help": "只备份第一次，后续保留最初版本",
        "field.write_dtype_keys.label": "同时改写 half_type / amp_dtype",
        "field.write_dtype_keys.help": "仅当目标为 fp16 时改写 half_type / amp_dtype 为 fp16；fp32 目标会保留原值，避免非法值",
        "field.include_cluster.label": "同时转换 kmeans / cluster 权重",
        "field.include_cluster.help": "聚类质心仍是 fp16 时容易出现 dtype 不匹配",
        "field.job_id.label": "任务 ID（可选）",
        "field.job_id.help": "格式如 20261107-165500",
        "field.job_id.placeholder": "留空查看最近一次任务",
        "option.target.fp32.label": "fp32（高精度，最稳，推荐）",
        "option.target.fp16.label": "fp16（省显存，加载更快）",
        "option.device.auto.label": "自动（有显卡就用 GPU）",
        "option.device.cpu.label": "CPU",
        "option.device.nvidia.label": "NVIDIA 显卡（CUDA）",
        "option.device.amd.label": "AMD 显卡（ROCm）",
        # ---- ui：动作 ----
        "action.probe.label": "环境自检",
        "action.start.label": "开始转换",
        "action.status.label": "查看进度",
        "action.cancel.label": "取消任务",
        # ---- ui：页面固定文案 ----
        "ui.strings.run": "运行",
        "ui.strings.busy": "处理中…",
        "ui.strings.result": "结果",
        "ui.strings.empty": "暂无输出。",
        "ui.strings.clear": "清空",
        "ui.strings.preview": "预览模式：宿主动作已禁用。",
        "ui.strings.loading": "加载中…",
        "ui.strings.loadFailed": "加载界面文案失败。",
        "ui.strings.offline": "XB-SVCB API 离线。",
        # ---- 公共 ----
        "common.unknown": "未知版本",
        "vendor.nvidia": "CUDA",
        "vendor.amd": "ROCm",
        "vendor.cpu": "CPU",
        "vendor.unknown": "未知",
        # ---- probe_env ----
        "probe.gpu_on": "显卡：NVIDIA 已检测到（nvidia-smi 可用）",
        "probe.gpu_off": "显卡：NVIDIA 没有检测到（nvidia-smi 不可用）",
        "probe.ok": "✅ {path}",
        "probe.version": "    Python {python} / torch {torch}",
        "probe.cuda": "    ✅ torch 是 CUDA 版：设备选“NVIDIA GPU”会用显卡。",
        "probe.rocm": "    ✅ torch 是 ROCm 版：设备选“AMD GPU”会用显卡。",
        "probe.cpu": "    ⚠ torch 是 CPU 版（{build}）：目前只能用 CPU。",
        "probe.tip_nvidia": "       N 卡：pip install torch --index-url https://download.pytorch.org/whl/cu121",
        "probe.tip_amd": "       A 卡：pip install torch --index-url https://download.pytorch.org/whl/rocm6.2",
        "probe.saved": "已保存为默认解释器。",
        "probe.fail": "❌ {path}\n    {error}",
        "probe.none": "没有找到候选解释器。请手动填写 .venv-svc\\Scripts\\python.exe。",
        "probe.none_import": "\n以上解释器都不能 import torch。",
        "probe.error_missing": "文件不存在",
        "probe.error_timeout": "探测超时（>{timeout:.0f}s）",
        "probe.error_spawn": "无法启动：{exc}",
        "probe.error_exit": "退出码 {code}",
        "probe.error_no_output": "没有输出",
        "probe.error_bad_json": "输出不是 JSON",
        # ---- 解释器选择 ----
        "pick.fail_vendor": "- {path}: torch 是 {vendor} 版，不是目标显卡版本",
        "pick.fail": "- {path}: {error}",
        "pick.none": "没有可用的候选路径",
        "pick.target_nvidia": "NVIDIA（CUDA）",
        "pick.target_amd": "AMD（ROCm）",
        "pick.no_vendor": "没有找到带 {target} 版 torch 的解释器。给现有解释器装对应版本 torch，或把设备改成“自动/CPU”。\n{detail}",
        "pick.no_torch": "没有找到带 torch 的 Python 解释器。请在“Python 解释器”里填写 XB-SVCB 自带的 .venv-svc\\Scripts\\python.exe 或你自己的 torch 环境。\n{detail}",
        # ---- start ----
        "start.need_dir": "请先填写模型目录，例如 G:\\So-VITS-SVC_天童爱丽丝。",
        "start.dir_missing": "模型目录不存在：{folder}",
        "start.bad_target": "只支持 fp32 与 fp16，收到：{target}",
        "start.bad_device": "不支持的计算设备：{device}",
        "start.busy": "任务 {job} 仍在运行，请等它结束或先取消。",
        "start.no_model": "目录里没有找到 model.pth / diff_model.pt（也识别 model_fp16.pth、model_fp32.pth）。",
        "start.no_nvidia": "没有检测到 NVIDIA 显卡（找不到 nvidia-smi）。把“计算设备”改成“自动”或“CPU”。",
        "start.not_cuda": "设备选了 NVIDIA GPU，但这个解释器里不是 CUDA 版 torch（{build}）。给它装 CUDA 版 torch，或把设备改成“自动/CPU”。",
        "start.not_rocm": "设备选了 AMD 显卡，但这个解释器的 torch 不是 ROCm 版（{build}）。装 ROCm 版 torch，或把设备改成“自动/CPU”。",
        "start.no_converter": "插件包缺少 converter.py，请重新安装插件。",
        "start.spawn_fail": "无法启动转换进程：{exc}",
        "start.done": "已开始后台转换：{job}",
        "start.target": "目标精度：{target}（{direction}）",
        "start.direction.fp16": "fp32 -> fp16（省显存）",
        "start.direction.fp32": "fp16 -> fp32（高精度）",
        "start.device": "设备：{device}",
        "start.files": "文件：{files}",
        "start.no_files": "（无）",
        "start.interpreter": "解释器：{python}",
        "start.note": "源精度由权重自动识别，已是目标精度时会跳过。转换在独立进程中运行，关闭页面不会中断。点“查看进度”查询结果。",
        "device.auto": "自动（有显卡就用 GPU）",
        "device.cpu": "CPU",
        "device.nvidia": "NVIDIA GPU",
        "device.amd": "AMD GPU",
        "stage.queued": "已排队",
        "stage.started": "后台进程已启动",
        "stage.cancelled": "已取消",
        # ---- status ----
        "status.none": "还没有转换任务。填写模型目录后点“开始转换”。",
        "status.no_job": "找不到任务 {job}。",
        "status.no_state": "任务 {job} 还没有写入状态。",
        "status.header": "任务 {job}",
        "status.state": "状态：{state}  {percent}%",
        "status.stage": "阶段：{stage}",
        "status.dead": "⚠ 后台进程已不在运行，任务可能被系统或宿主终止；可以重新点“开始转换”。",
        "status.starting": "… 进程正在启动（torch 首次导入通常需要几秒）",
        "status.device": "设备：{device}",
        "status.skip": "跳过 {source}：{reason}",
        "status.file": "{source} -> {name}：{precision}，转换 {n} 个张量（{size} MB）",
        "status.config": "配置 {note}",
        "status.log": "日志（末尾）：",
        "status.bad_job": "任务号格式不对：{text}（应形如 20261205-131500）",
        # ---- cancel ----
        "cancel.none": "没有可取消的任务。",
        "cancel.no_job": "找不到任务 {job}。",
        "cancel.finished": "任务 {job} 已经结束（{state}）。",
        "cancel.dead": "任务 {job} 的进程已不在运行，已标记为已取消。",
        "cancel.kill_fail": "结束进程失败：{exc}",
        "cancel.still_running": "结束进程失败（PID {pid} 仍在运行）{detail}",
        "cancel.detail": "：{detail}",
        "cancel.done": "已结束任务 {job}（PID {pid}），状态标记为已取消。",
        "cancel.msg_self_exit": "进程已自行退出，标记为已取消。",
        "cancel.msg_user": "用户手动取消；模型目录里可能留下 *_fp16.tmp / *_fp32.tmp 半成品，删掉再重跑即可。",
    },
    "en": {
        # ---- ui: plugin / page ----
        "plugin.name": "So-VITS Model Precision Converter",
        "plugin.description": "Switch So-VITS-SVC model.pth, diff_model.pt and config files between fp32 and fp16. Runs in the background with progress polling. How to use: 1. pick the model folder 2. choose the target precision 3. check the environment 4. start 5. view progress.",
        "page.title": "Model precision conversion",
        "page.description": "How to use: 1. pick the model folder 2. choose the target precision (fp16 saves VRAM / fp32 is higher precision) 3. choose the compute device (CPU / NVIDIA / AMD) 4. click Check environment 5. click Start conversion 6. click View progress. Sources can be model.pth or a previously converted *_fp16 / *_fp32 file; configs are patched too.",
        # ---- ui: fields ----
        "field.model_dir.label": "Model folder",
        "field.model_dir.help": "Put model.pth, diff_model.pt, config.json and config.yaml in the folder. Previously converted model_fp16.pth / model_fp32.pth can also be used as sources.",
        "field.model_dir.placeholder": "G:\\So-VITS-SVC\\my-model",
        "field.target.label": "Target precision",
        "field.target.help": "Only fp32 and fp16 convert both ways. Existing *_fp16 / *_fp32 files are also accepted as sources.",
        "field.device.label": "Compute device",
        "field.device.help": "dtype conversion is mostly limited by disk I/O; a GPU is not faster. The interpreter needs a matching torch build, and it falls back to CPU when VRAM is short.",
        "field.interpreter.label": "Python interpreter (optional)",
        "field.interpreter.help": "Must be able to import torch, e.g. G:\\XB-SVCB\\.venv-svc\\Scripts\\python.exe",
        "field.interpreter.placeholder": "Leave empty to auto-detect",
        "field.backup.label": "Back up configs as .bak before patching",
        "field.backup.help": "Only the first backup is kept; later runs keep the original version.",
        "field.write_dtype_keys.label": "Also rewrite half_type / amp_dtype",
        "field.write_dtype_keys.help": "half_type / amp_dtype are rewritten to fp16 only when the target is fp16; fp32 targets keep the original values to avoid invalid ones.",
        "field.include_cluster.label": "Also convert kmeans / cluster weights",
        "field.include_cluster.help": "Leaving cluster centroids in fp16 often causes dtype mismatches.",
        "field.job_id.label": "Job ID (optional)",
        "field.job_id.help": "Format: 20261107-165500",
        "field.job_id.placeholder": "Leave empty to view the latest job",
        "option.target.fp32.label": "fp32 (high precision, safest, recommended)",
        "option.target.fp16.label": "fp16 (saves VRAM, loads faster)",
        "option.device.auto.label": "Auto (use GPU if available)",
        "option.device.cpu.label": "CPU",
        "option.device.nvidia.label": "NVIDIA GPU (CUDA)",
        "option.device.amd.label": "AMD GPU (ROCm)",
        # ---- ui: actions ----
        "action.probe.label": "Check environment",
        "action.start.label": "Start conversion",
        "action.status.label": "View progress",
        "action.cancel.label": "Cancel job",
        # ---- ui: fixed page strings ----
        "ui.strings.run": "Run",
        "ui.strings.busy": "Working…",
        "ui.strings.result": "Result",
        "ui.strings.empty": "No output yet.",
        "ui.strings.clear": "Clear",
        "ui.strings.preview": "Preview mode: host actions are disabled.",
        "ui.strings.loading": "Loading…",
        "ui.strings.loadFailed": "Failed to load UI strings.",
        "ui.strings.offline": "XB-SVCB API is offline.",
        # ---- common ----
        "common.unknown": "unknown version",
        "vendor.nvidia": "CUDA",
        "vendor.amd": "ROCm",
        "vendor.cpu": "CPU",
        "vendor.unknown": "unknown",
        # ---- probe_env ----
        "probe.gpu_on": "GPU: NVIDIA detected (nvidia-smi is available)",
        "probe.gpu_off": "GPU: no NVIDIA detected (nvidia-smi is unavailable)",
        "probe.ok": "✅ {path}",
        "probe.version": "    Python {python} / torch {torch}",
        "probe.cuda": "    ✅ CUDA build of torch: choose “NVIDIA GPU” to use the GPU.",
        "probe.rocm": "    ✅ ROCm build of torch: choose “AMD GPU” to use the GPU.",
        "probe.cpu": "    ⚠ CPU build of torch ({build}): only CPU can be used right now.",
        "probe.tip_nvidia": "       NVIDIA: pip install torch --index-url https://download.pytorch.org/whl/cu121",
        "probe.tip_amd": "       AMD: pip install torch --index-url https://download.pytorch.org/whl/rocm6.2",
        "probe.saved": "Saved as the default interpreter.",
        "probe.fail": "❌ {path}\n    {error}",
        "probe.none": "No candidate interpreter found. Enter .venv-svc\\Scripts\\python.exe manually.",
        "probe.none_import": "\nNone of the interpreters above can import torch.",
        "probe.error_missing": "File does not exist",
        "probe.error_timeout": "Probe timed out (>{timeout:.0f}s)",
        "probe.error_spawn": "Cannot start: {exc}",
        "probe.error_exit": "Exit code {code}",
        "probe.error_no_output": "No output",
        "probe.error_bad_json": "Output is not JSON",
        # ---- interpreter selection ----
        "pick.fail_vendor": "- {path}: torch is a {vendor} build, not the target GPU build",
        "pick.fail": "- {path}: {error}",
        "pick.none": "No usable candidate paths",
        "pick.target_nvidia": "NVIDIA (CUDA)",
        "pick.target_amd": "AMD (ROCm)",
        "pick.no_vendor": "No interpreter with a {target} build of torch was found. Install the matching torch into an existing interpreter, or change the device to “Auto/CPU”.\n{detail}",
        "pick.no_torch": "No Python interpreter with torch was found. Fill “Python interpreter” with XB-SVCB's bundled .venv-svc\\Scripts\\python.exe or your own torch environment.\n{detail}",
        # ---- start ----
        "start.need_dir": "Fill in the model folder first, e.g. G:\\So-VITS-SVC_MyModel.",
        "start.dir_missing": "Model folder does not exist: {folder}",
        "start.bad_target": "Only fp32 and fp16 are supported; got: {target}",
        "start.bad_device": "Unsupported compute device: {device}",
        "start.busy": "Job {job} is still running; wait for it to finish or cancel it first.",
        "start.no_model": "No model.pth / diff_model.pt found in the folder (model_fp16.pth and model_fp32.pth are recognized too).",
        "start.no_nvidia": "No NVIDIA GPU detected (nvidia-smi not found). Change “Compute device” to “Auto” or “CPU”.",
        "start.not_cuda": "NVIDIA GPU was selected, but torch in this interpreter is not a CUDA build ({build}). Install a CUDA build of torch, or change the device to “Auto/CPU”.",
        "start.not_rocm": "AMD GPU was selected, but torch in this interpreter is not a ROCm build ({build}). Install a ROCm build of torch, or change the device to “Auto/CPU”.",
        "start.no_converter": "The plugin package is missing converter.py; reinstall the plugin.",
        "start.spawn_fail": "Cannot start the conversion process: {exc}",
        "start.done": "Background conversion started: {job}",
        "start.target": "Target precision: {target} ({direction})",
        "start.direction.fp16": "fp32 -> fp16 (saves VRAM)",
        "start.direction.fp32": "fp16 -> fp32 (high precision)",
        "start.device": "Device: {device}",
        "start.files": "Files: {files}",
        "start.no_files": "(none)",
        "start.interpreter": "Interpreter: {python}",
        "start.note": "Source precision is detected from the weights; files already at the target are skipped. Conversion runs in a separate process, so closing the page will not stop it. Click “View progress” for the result.",
        "device.auto": "Auto (use GPU if available)",
        "device.cpu": "CPU",
        "device.nvidia": "NVIDIA GPU",
        "device.amd": "AMD GPU",
        "stage.queued": "Queued",
        "stage.started": "Background process started",
        "stage.cancelled": "Cancelled",
        # ---- status ----
        "status.none": "No conversion job yet. Fill in the model folder and click “Start conversion”.",
        "status.no_job": "Job {job} not found.",
        "status.no_state": "Job {job} has not written any status yet.",
        "status.header": "Job {job}",
        "status.state": "State: {state}  {percent}%",
        "status.stage": "Stage: {stage}",
        "status.dead": "⚠ The background process is no longer running; the task may have been terminated by the system or host. You can click “Start conversion” again.",
        "status.starting": "… The process is starting (the first torch import usually takes a few seconds)",
        "status.device": "Device: {device}",
        "status.skip": "Skipped {source}: {reason}",
        "status.file": "{source} -> {name}: {precision}, {n} tensors converted ({size} MB)",
        "status.config": "Config {note}",
        "status.log": "Log (tail):",
        "status.bad_job": "Bad job ID format: {text} (expected e.g. 20261205-131500)",
        # ---- cancel ----
        "cancel.none": "No job to cancel.",
        "cancel.no_job": "Job {job} not found.",
        "cancel.finished": "Job {job} has already finished ({state}).",
        "cancel.dead": "Job {job}'s process is no longer running; marked as cancelled.",
        "cancel.kill_fail": "Failed to end the process: {exc}",
        "cancel.still_running": "Failed to end the process (PID {pid} is still running) {detail}",
        "cancel.detail": ": {detail}",
        "cancel.done": "Ended job {job} (PID {pid}); marked as cancelled.",
        "cancel.msg_self_exit": "The process exited by itself; marked as cancelled.",
        "cancel.msg_user": "Cancelled by the user; half-written *_fp16.tmp / *_fp32.tmp files may remain in the model folder — delete them and rerun.",
    },
    "ja": {
        # ---- ui: プラグイン / ページ ----
        "plugin.name": "So-VITS モデル精度変換",
        "plugin.description": "So-VITS-SVC の model.pth、diff_model.pt、設定ファイルを fp32 と fp16 の間で双方向に切り替えます。バックグラウンドで動くので、進捗も確認できます。使い方は、①フォルダを指定、②ターゲット精度を選択、③チェック、④スタート、⑤進捗を確認です。",
        "page.title": "モデル精度変換",
        "page.description": "使い方は、①モデルのフォルダを指定、②ターゲット精度（fp16 は VRAM 節約、fp32 は高精度）を選択、③デバイス（CPU / NVIDIA / AMD）を選択、④チェックを押す、⑤スタートを押す、⑥進捗を確認です。元ファイルは model.pth でも、前回変換した *_fp16 / *_fp32 でもかまいません。設定ファイルも一緒に書き換えます。",
        # ---- ui: フィールド ----
        "field.model_dir.label": "モデルのフォルダ",
        "field.model_dir.help": "model.pth、diff_model.pt、config.json、config.yaml を入れたフォルダです。変換済みの model_fp16.pth / model_fp32.pth も元ファイルとして使えます。",
        "field.model_dir.placeholder": "G:\\So-VITS-SVC_モデル",
        "field.target.label": "ターゲット精度",
        "field.target.help": "fp32 と fp16 の双方向のみ対応しています。すでにある *_fp16 / *_fp32 ファイルも元ファイルとして扱います。",
        "field.device.label": "デバイス",
        "field.device.help": "dtype の変換は主にディスクの読み書きがボトルネックで、GPU でも速くなりません。対応する torch が必要で、VRAM が足りないときは CPU に戻ります。",
        "field.interpreter.label": "Python インタプリタ（オプション）",
        "field.interpreter.help": "torch を import できる必要があります。例：G:\\XB-SVCB\\.venv-svc\\Scripts\\python.exe",
        "field.interpreter.placeholder": "空欄なら自動検出",
        "field.backup.label": "設定を書き換える前に .bak でバックアップ",
        "field.backup.help": "バックアップは最初の 1 回だけです。2 回め以降は最初の版を残します。",
        "field.write_dtype_keys.label": "half_type / amp_dtype も書き換える",
        "field.write_dtype_keys.help": "ターゲットが fp16 のときだけ half_type / amp_dtype を fp16 に書き換えます。fp32 のときは元の値を残し、不正な値を避けます。",
        "field.include_cluster.label": "kmeans / cluster の重みも変換",
        "field.include_cluster.help": "クラスタ重心が fp16 のままだと dtype の不一致が起きやすいです。",
        "field.job_id.label": "ジョブ ID（オプション）",
        "field.job_id.help": "例：20261107-165500",
        "field.job_id.placeholder": "空欄なら最新のジョブを表示",
        "option.target.fp32.label": "fp32（高精度・最も安定・おすすめ）",
        "option.target.fp16.label": "fp16（VRAM 節約・読み込み高速）",
        "option.device.auto.label": "自動（GPU があれば使用）",
        "option.device.cpu.label": "CPU",
        "option.device.nvidia.label": "NVIDIA GPU（CUDA）",
        "option.device.amd.label": "AMD GPU（ROCm）",
        # ---- ui: アクション ----
        "action.probe.label": "環境チェック",
        "action.start.label": "変換をスタート",
        "action.status.label": "進捗を表示",
        "action.cancel.label": "ジョブをキャンセル",
        # ---- ui: 固定文言 ----
        "ui.strings.run": "開始",
        "ui.strings.busy": "変換中…",
        "ui.strings.result": "結果",
        "ui.strings.empty": "まだ出力はありません。",
        "ui.strings.clear": "クリア",
        "ui.strings.preview": "プレビューモード：ホストのアクションは無効です。",
        "ui.strings.loading": "読み込み中…",
        "ui.strings.loadFailed": "UI テキストの読み込みに失敗しました。",
        "ui.strings.offline": "XB-SVCB API はオフラインです。",
        # ---- 共通 ----
        "common.unknown": "不明な版",
        "vendor.nvidia": "CUDA",
        "vendor.amd": "ROCm",
        "vendor.cpu": "CPU",
        "vendor.unknown": "不明",
        # ---- probe_env ----
        "probe.gpu_on": "GPU：NVIDIA を検出しました（nvidia-smi が使えます）",
        "probe.gpu_off": "GPU：NVIDIA は検出できません（nvidia-smi が使えません）",
        "probe.ok": "✅ {path}",
        "probe.version": "    Python {python} / torch {torch}",
        "probe.cuda": "    ✅ torch は CUDA 版です。デバイスを「NVIDIA GPU」にすると GPU で動きます。",
        "probe.rocm": "    ✅ torch は ROCm 版です。デバイスを「AMD GPU」にすると GPU で動きます。",
        "probe.cpu": "    ⚠ torch は CPU 版です（{build}）。いまは CPU だけで動きます。",
        "probe.tip_nvidia": "       NVIDIA：pip install torch --index-url https://download.pytorch.org/whl/cu121",
        "probe.tip_amd": "       AMD：pip install torch --index-url https://download.pytorch.org/whl/rocm6.2",
        "probe.saved": "既定のインタプリタとしてセーブしました。",
        "probe.fail": "❌ {path}\n    {error}",
        "probe.none": "候補のインタプリタが見つかりません。.venv-svc\\Scripts\\python.exe を手動で入力してください。",
        "probe.none_import": "\n上のインタプリタはどれも torch を import できません。",
        "probe.error_missing": "ファイルがありません",
        "probe.error_timeout": "タイムアウトしました（{timeout:.0f}s 超）",
        "probe.error_spawn": "起動できません：{exc}",
        "probe.error_exit": "終了コード {code}",
        "probe.error_no_output": "出力がありません",
        "probe.error_bad_json": "出力が JSON ではありません",
        # ---- インタプリタ選択 ----
        "pick.fail_vendor": "- {path}: torch が {vendor} 版で、ターゲットの GPU 版ではありません",
        "pick.fail": "- {path}: {error}",
        "pick.none": "使える候補パスがありません",
        "pick.target_nvidia": "NVIDIA（CUDA）",
        "pick.target_amd": "AMD（ROCm）",
        "pick.no_vendor": "{target} 版の torch を持つインタプリタが見つかりません。いまのインタプリタにその版の torch を入れるか、デバイスを「自動/CPU」にしてください。\n{detail}",
        "pick.no_torch": "torch を持つ Python インタプリタが見つかりません。「Python インタプリタ」に XB-SVCB 内蔵の .venv-svc\\Scripts\\python.exe か、ご自身の torch 環境を入力してください。\n{detail}",
        # ---- start ----
        "start.need_dir": "最初にモデルのフォルダを指定してください。例：G:\\So-VITS-SVC_モデル。",
        "start.dir_missing": "モデルのフォルダがありません：{folder}",
        "start.bad_target": "fp32 と fp16 だけに対応しています。受け取った値：{target}",
        "start.bad_device": "対応していないデバイスです：{device}",
        "start.busy": "ジョブ {job} はまだ動いています。終わるのを待つか、キャンセルしてください。",
        "start.no_model": "フォルダに model.pth / diff_model.pt が見つかりません（model_fp16.pth、model_fp32.pth も対象です）。",
        "start.no_nvidia": "NVIDIA の GPU を検出できません（nvidia-smi が見つかりません）。「デバイス」を「自動」か「CPU」にしてください。",
        "start.not_cuda": "デバイスは NVIDIA GPU ですが、このインタプリタの torch は CUDA 版ではありません（{build}）。CUDA 版の torch を入れるか、デバイスを「自動/CPU」にしてください。",
        "start.not_rocm": "デバイスは AMD ですが、このインタプリタの torch は ROCm 版ではありません（{build}）。ROCm 版の torch を入れるか、デバイスを「自動/CPU」にしてください。",
        "start.no_converter": "プラグインに converter.py がありません。プラグインを入れ直してください。",
        "start.spawn_fail": "変換プロセスを起動できません：{exc}",
        "start.done": "バックグラウンド変換を開始しました：{job}",
        "start.target": "ターゲット精度：{target}（{direction}）",
        "start.direction.fp16": "fp32 -> fp16（VRAM 節約）",
        "start.direction.fp32": "fp16 -> fp32（高精度）",
        "start.device": "デバイス：{device}",
        "start.files": "ファイル：{files}",
        "start.no_files": "（なし）",
        "start.interpreter": "インタプリタ：{python}",
        "start.note": "元の精度は重みから自動で判定します。すでにターゲット精度ならスキップします。変換は別プロセスで動くので、ページを閉じても止まりません。「進捗を表示」で結果を確認してください。",
        "device.auto": "自動（GPU があれば使用）",
        "device.cpu": "CPU",
        "device.nvidia": "NVIDIA GPU",
        "device.amd": "AMD GPU",
        "stage.queued": "待機中",
        "stage.started": "バックグラウンドプロセスを開始しました",
        "stage.cancelled": "キャンセル済み",
        # ---- status ----
        "status.none": "変換ジョブはまだありません。フォルダを指定してから「変換をスタート」を押してください。",
        "status.no_job": "ジョブ {job} が見つかりません。",
        "status.no_state": "ジョブ {job} はまだステータスがありません。",
        "status.header": "ジョブ {job}",
        "status.state": "ステータス：{state}  {percent}%",
        "status.stage": "段階：{stage}",
        "status.dead": "⚠ バックグラウンドプロセスが動いていません。システムかホストに終了された可能性があります。「変換をスタート」をもう一度押せます。",
        "status.starting": "… プロセスを起動中です（torch の初回 import には少し時間がかかります）",
        "status.device": "デバイス：{device}",
        "status.skip": "{source} をスキップ：{reason}",
        "status.file": "{source} -> {name}：{precision}、{n} 個のテンソルを変換（{size} MB）",
        "status.config": "設定 {note}",
        "status.log": "ログ（末尾）：",
        "status.bad_job": "ジョブ ID の形式が違います：{text}（20261205-131500 のような形式です）",
        # ---- cancel ----
        "cancel.none": "取り消せるジョブがありません。",
        "cancel.no_job": "ジョブ {job} が見つかりません。",
        "cancel.finished": "ジョブ {job} はすでに終了しています（{state}）。",
        "cancel.dead": "ジョブ {job} のプロセスが動いていないので、キャンセル済みにしました。",
        "cancel.kill_fail": "プロセスの終了に失敗しました：{exc}",
        "cancel.still_running": "プロセスの終了に失敗しました（PID {pid} がまだ動いています）{detail}",
        "cancel.detail": "：{detail}",
        "cancel.done": "ジョブ {job}（PID {pid}）を終了し、キャンセル済みにしました。",
        "cancel.msg_self_exit": "プロセスが自然に終了したので、キャンセル済みにしました。",
        "cancel.msg_user": "ユーザーが手動でキャンセルしました。モデルのフォルダに *_fp16.tmp / *_fp32.tmp の中途半端なファイルが残ることがあります。消してからもう一度スタートしてください。",
    },
}


def _t(lang: str, key: str, **kw: Any) -> str:
    table = _MSG.get(lang) or _MSG["zh"]
    text = table.get(key) or _MSG["zh"].get(key) or key
    return text.format(**kw) if kw else text


def _state_label(lang: str, state: str) -> str:
    table = _STATE_LABELS.get(lang) or _STATE_LABELS["zh"]
    return table.get(state, state)


# --------------------------------------------------------------------- ui 文案

# 字段顺序 = 清单 pages[0].fields 的顺序；label/help/placeholder 由 _MSG 提供。
_FIELDS: list[dict[str, Any]] = [
    {"id": "model_dir", "type": "text", "default": "", "placeholder_key": "field.model_dir.placeholder", "browse": "dir"},
    {
        "id": "target",
        "type": "select",
        "default": "fp32",
        "options": [
            {"value": "fp32", "label_key": "option.target.fp32.label"},
            {"value": "fp16", "label_key": "option.target.fp16.label"},
        ],
    },
    {
        "id": "device",
        "type": "select",
        "default": "auto",
        "options": [
            {"value": "auto", "label_key": "option.device.auto.label"},
            {"value": "cpu", "label_key": "option.device.cpu.label"},
            {"value": "nvidia", "label_key": "option.device.nvidia.label"},
            {"value": "amd", "label_key": "option.device.amd.label"},
        ],
    },
    {"id": "interpreter", "type": "text", "default": "", "placeholder_key": "field.interpreter.placeholder", "browse": "file"},
    {"id": "backup", "type": "switch", "default": True},
    {"id": "write_dtype_keys", "type": "switch", "default": True},
    {"id": "include_cluster", "type": "switch", "default": True},
    {"id": "job_id", "type": "text", "default": "", "placeholder_key": "field.job_id.placeholder"},
]

_ACTION_IDS = ("probe", "start", "status", "cancel")

# ---------------------------------------------------- 实时/浏览/复制 文案扩展

_MSG_EXTRA: dict[str, dict[str, str]] = {
    "zh": {
        "ui.credits": "创作者：3X科技 · DeepSeek（AI 协作）",
        "ui.strings.credits": "创作者：3X科技 · DeepSeek（AI 协作）",
        "ui.strings.liveTitle": "实时进度",
        "ui.strings.liveRunning": "运行中",
        "ui.strings.liveIdle": "已结束",
        "ui.strings.browse": "浏览…",
        "ui.strings.browseFile": "选择文件",
        "ui.strings.browseDir": "选择文件夹",
        "ui.strings.browseFileTitle": "选择文件",
        "ui.strings.browseDirTitle": "选择文件夹",
        "ui.strings.useFile": "使用这个文件",
        "ui.strings.useFolder": "使用这个文件夹",
        "ui.strings.browseHint": "单击选择；进入文件夹请点文件夹名或用路径栏。",
        "ui.strings.emptyDir": "这个文件夹是空的",
        "ui.strings.browseNeedPick": "先选一个文件或文件夹。",
        "ui.strings.browseNeedFile": "先选一个文件。",
        "ui.strings.copying": "正在复制…",
        "live.idle": "暂无任务",
        "browse.missing": "路径不存在：{path}",
        "browse.denied": "无法读取这个目录：{error}",
        "copyin.missing": "要复制的文件不存在：{path}",
        "copyin.failed": "复制失败：{error}",
    },
    "en": {
        "ui.credits": "Created by 3X Tech · DeepSeek (AI collaboration)",
        "ui.strings.credits": "Created by 3X Tech · DeepSeek (AI collaboration)",
        "ui.strings.liveTitle": "Live progress",
        "ui.strings.liveRunning": "Running",
        "ui.strings.liveIdle": "Finished",
        "ui.strings.browse": "Browse…",
        "ui.strings.browseFile": "Choose file",
        "ui.strings.browseDir": "Choose folder",
        "ui.strings.browseFileTitle": "Choose a file",
        "ui.strings.browseDirTitle": "Choose a folder",
        "ui.strings.useFile": "Use this file",
        "ui.strings.useFolder": "Use this folder",
        "ui.strings.browseHint": "Click to select; click a folder name to open it, or type a path above.",
        "ui.strings.emptyDir": "This folder is empty",
        "ui.strings.browseNeedPick": "Pick a file or folder first.",
        "ui.strings.browseNeedFile": "Pick a file first.",
        "ui.strings.copying": "Copying…",
        "live.idle": "No active job",
        "browse.missing": "Path not found: {path}",
        "browse.denied": "Cannot read this folder: {error}",
        "copyin.missing": "File to copy not found: {path}",
        "copyin.failed": "Copy failed: {error}",
    },
    "ja": {
        "ui.credits": "制作：3X科技 · DeepSeek（AI 協力）",
        "ui.strings.credits": "制作：3X科技 · DeepSeek（AI 協力）",
        "ui.strings.liveTitle": "リアルタイム進捗",
        "ui.strings.liveRunning": "実行中",
        "ui.strings.liveIdle": "終了",
        "ui.strings.browse": "参照…",
        "ui.strings.browseFile": "ファイルを選択",
        "ui.strings.browseDir": "フォルダーを選択",
        "ui.strings.browseFileTitle": "ファイルを選択",
        "ui.strings.browseDirTitle": "フォルダーを選択",
        "ui.strings.useFile": "このファイルを使う",
        "ui.strings.useFolder": "このフォルダーを使う",
        "ui.strings.browseHint": "クリックで選択。フォルダー名をクリックすると中に入ります。",
        "ui.strings.emptyDir": "このフォルダーは空です",
        "ui.strings.browseNeedPick": "先にファイルかフォルダーを選んでください。",
        "ui.strings.browseNeedFile": "先にファイルを選んでください。",
        "ui.strings.copying": "コピー中…",
        "live.idle": "タスクはありません",
        "browse.missing": "パスが存在しません：{path}",
        "browse.denied": "このフォルダーを読めません：{error}",
        "copyin.missing": "コピーするファイルが見つかりません：{path}",
        "copyin.failed": "コピーに失敗しました：{error}",
    },
}

for _extra_lang, _extra_table in _MSG_EXTRA.items():
    _MSG.setdefault(_extra_lang, {}).update(_extra_table)

_ACTION_IDS = _ACTION_IDS + ("live",)

_UI_STRINGS = (
    "run", "busy", "result", "empty", "clear", "preview", "loading", "loadFailed", "offline",
    "credits", "liveTitle", "liveRunning", "liveIdle", "browse", "browseFile", "browseDir",
    "browseFileTitle", "browseDirTitle", "useFile", "useFolder", "browseHint", "emptyDir",
    "browseNeedPick", "browseNeedFile", "copying",
    "hosted", "previewBadge",
)


def _field_payload(lang: str, spec: dict[str, Any]) -> dict[str, Any]:
    field_id = spec["id"]
    placeholder_key = spec.get("placeholder_key")
    placeholder = _t(lang, placeholder_key) if placeholder_key else str(spec.get("placeholder") or "")
    options = [
        {"label": _t(lang, option["label_key"]), "value": option["value"]}
        for option in spec.get("options") or []
    ]
    return {
        "id": field_id,
        "type": spec["type"],
        "label": _t(lang, f"field.{field_id}.label"),
        "help": _t(lang, f"field.{field_id}.help"),
        "placeholder": placeholder,
        "default": spec["default"],
        "options": options,
        "browse": spec.get("browse", ""),
    }


def _ui_payload(lang: str) -> dict[str, Any]:
    fields = [_field_payload(lang, spec) for spec in _FIELDS]
    actions = [
        {"id": action_id, "label": _t(lang, f"action.{action_id}.label"), "primary": action_id == "start"}
        for action_id in _ACTION_IDS
    ]
    strings = {name: _t(lang, f"ui.strings.{name}") for name in _UI_STRINGS}
    return {
        "lang": lang,
        "plugin": {
            "name": _t(lang, "plugin.name"),
            "description": _t(lang, "plugin.description"),
        },
        "page": {
            "title": _t(lang, "page.title"),
            "description": _t(lang, "page.description"),
        },
        "fields": fields,
        "actions": actions,
        "strings": strings,
        "live": {"action": "live", "interval_ms": 1500, "job_field": "job_id"},
    }


# --------------------------------------------------------------------- 工具


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _as_bool(value: Any, default: bool) -> bool:
    """宿主可能传 bool，也可能传 "false" / "0" 这类字符串。"""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value).strip().lower()
    if text in ("", "none", "null"):
        return default
    if text in ("1", "true", "yes", "on", "y"):
        return True
    if text in ("0", "false", "no", "off", "n"):
        return False
    return default


def _as_path(raw: Any) -> Path | None:
    text = str(raw or "").strip().strip('"').strip("'")
    if not text:
        return None
    return Path(text).expanduser()


def _split_precision(stem: str) -> tuple[str, str]:
    """把 ``model_fp16`` 拆成 ``("model", "fp16")``；没有后缀则精度为空串。"""
    lowered = stem.lower()
    for suffix in PRECISION_SUFFIXES:
        if lowered.endswith(suffix):
            return stem[: -len(suffix)], suffix[1:]
    return stem, ""


def _output_name(name: str, target: str) -> str:
    path = Path(name)
    base, _ = _split_precision(path.stem)
    return f"{base}_{target}{path.suffix}"


def _is_discriminator(stem: str) -> bool:
    lowered = stem.lower()
    return lowered.startswith(_DISCRIMINATOR_PREFIXES)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _jobs_root(ctx: PluginContext) -> Path:
    root = ctx.data_dir / "jobs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _job_dir(ctx: PluginContext, job_id: str) -> Path:
    return _jobs_root(ctx) / job_id


def _latest_job(ctx: PluginContext) -> str:
    folders = sorted(
        (item for item in _jobs_root(ctx).iterdir() if item.is_dir() and _JOB_ID.match(item.name)),
        key=lambda item: item.name,
    )
    return folders[-1].name if folders else ""


def _tail(path: Path, limit: int = 1500) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    text = text.strip()
    return text[-limit:] if len(text) > limit else text


def _taskkill_path() -> str:
    root = os.environ.get("SystemRoot") or r"C:\Windows"
    candidate = Path(root) / "System32" / "taskkill.exe"
    return str(candidate) if candidate.is_file() else "taskkill"


# ----------------------------------------------------------------- 解释器探测


def _runtime_pythons(root: Path) -> list[Path]:
    """v1.0 的合并运行时：runtime.json 里 python.svc 等，配合 runtimes/<stack>。"""
    paths: list[Path] = []

    def add(value: Any) -> None:
        if not value:
            return
        candidate = Path(str(value))
        if not candidate.is_absolute():
            candidate = root / candidate
        if candidate not in paths:
            paths.append(candidate)

    try:
        payload = json.loads((root / "runtime.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        payload = {}
    python_map = payload.get("python") if isinstance(payload, dict) else None
    if isinstance(python_map, dict):
        for value in python_map.values():
            add(value)
    for pattern in ("runtimes/*/Scripts/python.exe", "runtimes/*/bin/python", "runtimes/*/python.exe"):
        for candidate in sorted(root.glob(pattern)):
            add(candidate)
    return paths


def _app_roots(ctx: PluginContext) -> list[Path]:
    """推断 XB-SVCB 安装根目录（.venv-svc 或 runtimes/ 就在它下面）。"""
    roots: list[Path] = []
    env_root = os.environ.get("XB_SVCB_HOME", "").strip()
    if env_root:
        roots.append(Path(env_root))

    starts = [Path(sys.executable).resolve(), Path(ctx.plugin_dir).resolve()]
    for start in starts:
        for parent in start.parents:
            if (
                (parent / "XB-SVCB.exe").is_file()
                or (parent / ".venv-svc").is_dir()
                or (parent / "runtime.json").is_file()
                or (parent / "runtimes").is_dir()
            ):
                roots.append(parent)
                break

    unique: list[Path] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def _candidates(ctx: PluginContext, values: dict[str, Any]) -> list[Path]:
    ordered: list[Path] = []

    def add(value: Any) -> None:
        if not value:
            return
        candidate = Path(str(value)).expanduser()
        if candidate not in ordered:
            ordered.append(candidate)

    add(values.get("interpreter"))
    add(ctx.config.get("interpreter"))
    # v1.0 起每个插件有独立 venv：装了 torch 就直接用它，省得去猜应用目录。
    plugin_python = getattr(ctx, "python_executable", None)
    if plugin_python:
        candidate = Path(str(plugin_python))
        if candidate.is_file() and _torch_build(candidate):
            add(candidate)

    for root in _app_roots(ctx):
        for candidate in _runtime_pythons(root):
            if candidate.is_file() and _torch_build(candidate):
                add(candidate)
        add(root / ".venv-svc" / "Scripts" / "python.exe")
        add(root / ".venv-vocal" / "Scripts" / "python.exe")
        add(root / ".venv-rvc" / "Scripts" / "python.exe")
        add(root / "tools" / "python312" / "python.exe")

    add(sys.executable)
    add(shutil.which("python"))
    add(shutil.which("python3"))
    return ordered


def _probe(python: Path, timeout: float = 25.0, lang: str = "zh") -> dict[str, Any]:
    if not python.is_file():
        return {"ok": False, "path": str(python), "error": _t(lang, "probe.error_missing")}
    try:
        completed = subprocess.run(
            [str(python), "-I", "-c", _PROBE_CODE],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=_NO_WINDOW,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "path": str(python),
            "error": _t(lang, "probe.error_timeout", timeout=timeout),
        }
    except OSError as exc:
        return {"ok": False, "path": str(python), "error": _t(lang, "probe.error_spawn", exc=exc)}

    if completed.returncode != 0:
        lines = (completed.stderr or "").strip().splitlines()
        return {
            "ok": False,
            "path": str(python),
            "error": lines[-1] if lines else _t(lang, "probe.error_exit", code=completed.returncode),
        }
    lines = (completed.stdout or "").strip().splitlines()
    if not lines:
        return {"ok": False, "path": str(python), "error": _t(lang, "probe.error_no_output")}
    try:
        info = json.loads(lines[-1])
    except ValueError:
        return {"ok": False, "path": str(python), "error": _t(lang, "probe.error_bad_json")}
    info["ok"] = True
    info["path"] = str(python)
    return info


def _torch_build(python: Path) -> str:
    site = python.parent.parent / "Lib" / "site-packages"
    for item in site.glob("torch-*.dist-info"):
        return item.name
    return ""


def _torch_vendor(python: Path) -> str:
    name = _torch_build(python).lower()
    if "rocm" in name or "hip" in name:
        return "amd"
    if "+cu" in name:
        return "nvidia"
    if "+cpu" in name:
        return "cpu"
    return ""


def _has_nvidia() -> bool:
    root = os.environ.get("SystemRoot") or r"C:\Windows"
    return (Path(root) / "System32" / "nvidia-smi.exe").is_file() or bool(shutil.which("nvidia-smi"))


def _ordered_candidates(
    ctx: PluginContext, values: dict[str, Any], want_vendor: str = ""
) -> list[Path]:
    paths = _candidates(ctx, values)
    explicit = str(values.get("interpreter") or "").strip()
    explicit_key = os.path.normcase(os.path.abspath(explicit)) if explicit else ""
    ordered: list[Path] = []
    seen: set[str] = set()

    def push(path: Path) -> None:
        key = os.path.normcase(os.path.abspath(str(path)))
        if key in seen:
            return
        seen.add(key)
        ordered.append(path)

    for path in paths:
        if explicit_key and os.path.normcase(os.path.abspath(str(path))) == explicit_key:
            push(path)
    for path in paths:
        vendor = _torch_vendor(path)
        if want_vendor and vendor == want_vendor:
            push(path)
        elif not want_vendor and vendor in ("nvidia", "amd"):
            push(path)
    for path in paths:
        push(path)
    return ordered


def _pick_interpreter(
    ctx: PluginContext, values: dict[str, Any], want_vendor: str = "", lang: str = "zh"
) -> Path:
    failures: list[str] = []
    for python in _ordered_candidates(ctx, values, want_vendor):
        if not python.is_file():
            continue
        info = _probe(python, lang=lang)
        if info.get("ok"):
            vendor = _torch_vendor(python)
            if want_vendor and vendor != want_vendor:
                failures.append(
                    _t(
                        lang,
                        "pick.fail_vendor",
                        path=python,
                        vendor=_t(lang, f"vendor.{vendor or 'unknown'}"),
                    )
                )
                continue
            ctx.config["interpreter"] = str(python)
            ctx.save_config()
            return python
        failures.append(_t(lang, "pick.fail", path=python, error=info.get("error")))
        if len(failures) >= 4:
            break
    detail = "\n".join(failures) if failures else _t(lang, "pick.none")
    if want_vendor:
        target = _t(lang, "pick.target_nvidia" if want_vendor == "nvidia" else "pick.target_amd")
        raise RuntimeError(_t(lang, "pick.no_vendor", target=target, detail=detail))
    raise RuntimeError(_t(lang, "pick.no_torch", detail=detail))


# ------------------------------------------------------------------- 文件识别


def _variant_names(names: tuple[str, ...], precision: str) -> tuple[str, ...]:
    return tuple(_output_name(name, precision) for name in names)


def _pick_main(folder: Path) -> Path | None:
    """主模型：原始名优先，其次上一次转换出的 _fp32 / _fp16 文件。"""
    for precision in ("", "fp32", "fp16"):
        for name in _MAIN_NAMES:
            candidate = folder / (name if not precision else _output_name(name, precision))
            if candidate.is_file():
                return candidate

    def usable(item: Path) -> bool:
        stem = item.stem.lower()
        return not _is_discriminator(stem) and not any(hint in stem for hint in _SKIP_HINTS)

    # 生成器命名（g_100.pth / generator_100.pth）优先于其它 .pth，判别器 d_*.pth 不碰。
    for item in sorted(folder.glob("*.pth")):
        if item.stem.lower().startswith(("g_", "g.", "generator")) and usable(item):
            return item
    for item in sorted(folder.glob("*.pth")):
        if usable(item):
            return item
    return None


def _pick_diff(folder: Path, main_model: Path | None) -> Path | None:
    """扩散模型：.pt 为准；不会把主模型当成扩散模型。"""
    for precision in ("", "fp32", "fp16"):
        for name in _DIFF_NAMES:
            candidate = folder / (name if not precision else _output_name(name, precision))
            if candidate.is_file() and candidate != main_model:
                return candidate

    for item in sorted(folder.glob("*.pt")):
        stem = item.stem.lower()
        if item == main_model or _is_discriminator(stem):
            continue
        if any(hint in stem for hint in _SKIP_HINTS):
            continue
        if "diff" in stem:
            return item
    return None


def _pick_config(folder: Path, names: tuple[str, ...], exclude: Path | None) -> Path | None:
    for name in names:
        candidate = folder / name
        if candidate.is_file() and candidate != exclude:
            return candidate
    return None


def _detect_files(folder: Path) -> dict[str, Any]:
    main_model = _pick_main(folder)
    diff_model = _pick_diff(folder, main_model)

    main_config = _pick_config(folder, _CONFIG_NAMES, None)
    diff_config = _pick_config(folder, _DIFF_CONFIG_NAMES, main_config)

    extras: list[Path] = []
    for pattern in _EXTRA_GLOBS:
        for item in sorted(folder.glob(pattern)):
            if item not in extras and item not in (main_model, diff_model):
                extras.append(item)

    return {
        "main_model": main_model,
        "diff_model": diff_model,
        "main_config": main_config,
        "diff_config": diff_config,
        "extras": extras,
    }


# --------------------------------------------------------------- 任务状态查询


def _pid_alive(pid: int) -> bool:
    """不额外起进程，直接问内核这个 PID 是否还活着。"""
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True

    import ctypes

    still_active = 259
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, int(pid))  # QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def _merge_status(path: Path, **fields: Any) -> None:
    data = _read_json(path)
    data.update(fields)
    data["updated_at"] = _now()
    _write_json(path, data)


def _seconds_since(text: Any) -> float:
    try:
        return (datetime.now() - datetime.strptime(str(text), "%Y-%m-%d %H:%M:%S")).total_seconds()
    except (TypeError, ValueError):
        return 9999.0


def _status_path(ctx: PluginContext, job_id: str) -> Path:
    return _job_dir(ctx, job_id) / "status.json"


def _resolve_job_id(raw: Any, ctx: PluginContext, lang: str = "zh") -> tuple[str, str]:
    """返回 (任务号, 错误信息)；任务号只接受 YYYYMMDD-HHMMSS，避免路径穿越。"""
    text = str(raw or "").strip()
    if not text:
        return _latest_job(ctx), ""
    if not _JOB_ID.match(text):
        return "", _t(lang, "status.bad_job", text=text)
    return text, ""


def _describe_precision(item: dict[str, Any]) -> str:
    target = str(item.get("target") or "")
    histogram = item.get("source_dtypes") or {}
    if not isinstance(histogram, dict) or not histogram:
        return f"-> {target}"
    counts = {str(key): int(value) for key, value in histogram.items() if int(value) > 0}
    if not counts:
        return f"-> {target}"
    source = max(counts, key=counts.get)
    label = {"float16": "fp16", "float32": "fp32", "float64": "fp64"}.get(source, source)
    return f"{label} -> {target}"


# --------------------------------------------------------------------- 动作


@plugin.on_enable
def on_enable(ctx: PluginContext) -> None:
    ctx.config.setdefault("interpreter", "")
    ctx.config.setdefault("last_job", "")
    ctx.config.setdefault("lang", "zh")
    ctx.save_config()


@plugin.action("ui")
def ui(ctx: PluginContext, values: dict[str, Any]) -> dict[str, Any]:
    lang = _lang(values or {}, ctx)
    ctx.config["lang"] = lang
    ctx.save_config()
    return _ui_payload(lang)


@plugin.action("probe_env")
def probe_env(ctx: PluginContext, values: dict[str, Any]) -> str:
    lang = _lang(values or {}, ctx)
    ctx.config["lang"] = lang
    ctx.save_config()
    lines: list[str] = []
    gpu = _has_nvidia()
    lines.append(_t(lang, "probe.gpu_on" if gpu else "probe.gpu_off"))
    for python in _candidates(ctx, values)[:5]:
        if not python.is_file():
            continue
        info = _probe(python, lang=lang)
        if info.get("ok"):
            vendor = _torch_vendor(python)
            lines.append(_t(lang, "probe.ok", path=python))
            lines.append(
                _t(
                    lang,
                    "probe.version",
                    python=info.get("python"),
                    torch=info.get("torch"),
                )
            )
            if vendor == "nvidia":
                lines.append(_t(lang, "probe.cuda"))
            elif vendor == "amd":
                lines.append(_t(lang, "probe.rocm"))
            else:
                lines.append(
                    _t(
                        lang,
                        "probe.cpu",
                        build=_torch_build(python) or _t(lang, "common.unknown"),
                    )
                )
                if gpu:
                    lines.append(_t(lang, "probe.tip_nvidia"))
                lines.append(_t(lang, "probe.tip_amd"))
            ctx.config["interpreter"] = str(python)
            ctx.save_config()
            lines.append(_t(lang, "probe.saved"))
            return "\n".join(lines)
        lines.append(_t(lang, "probe.fail", path=python, error=info.get("error")))
    if not lines[1:]:
        return _t(lang, "probe.none")
    lines.append(_t(lang, "probe.none_import"))
    return "\n".join(lines)


@plugin.action("start")
def start(ctx: PluginContext, values: dict[str, Any]) -> str:
    lang = _lang(values or {}, ctx)
    ctx.config["lang"] = lang
    ctx.save_config()
    folder = _as_path(values.get("model_dir"))
    if folder is None:
        raise ValueError(_t(lang, "start.need_dir"))
    if not folder.is_dir():
        raise ValueError(_t(lang, "start.dir_missing", folder=folder))

    target = str(values.get("target") or "fp32").strip().lower()
    if target not in TARGETS:
        raise ValueError(_t(lang, "start.bad_target", target=target))

    device = str(values.get("device") or "auto").strip().lower()
    if device == "cuda":
        device = "nvidia"
    if device not in ("auto", "cpu", "nvidia", "amd"):
        raise ValueError(_t(lang, "start.bad_device", device=device))
    vendor = device if device in ("nvidia", "amd") else ""

    current = str(ctx.config.get("last_job") or "")
    if current:
        data = _read_json(_status_path(ctx, current))
        if data.get("state") in ("queued", "running") and _pid_alive(int(data.get("pid") or 0)):
            raise ValueError(_t(lang, "start.busy", job=current))

    files = _detect_files(folder)
    if files["main_model"] is None and files["diff_model"] is None:
        raise ValueError(_t(lang, "start.no_model"))

    python = _pick_interpreter(ctx, values, want_vendor=vendor, lang=lang)
    if device == "nvidia":
        if not _has_nvidia():
            raise RuntimeError(_t(lang, "start.no_nvidia"))
        if _torch_vendor(python) != "nvidia":
            raise RuntimeError(
                _t(
                    lang,
                    "start.not_cuda",
                    build=_torch_build(python) or _t(lang, "common.unknown"),
                )
            )
    if device == "amd" and _torch_vendor(python) != "amd":
        raise RuntimeError(
            _t(
                lang,
                "start.not_rocm",
                build=_torch_build(python) or _t(lang, "common.unknown"),
            )
        )
    converter = ctx.plugin_dir / "converter.py"
    if not converter.is_file():
        raise RuntimeError(_t(lang, "start.no_converter"))

    include_cluster = _as_bool(values.get("include_cluster"), True)
    extras = [str(item) for item in files["extras"]] if include_cluster else []

    job_id = time.strftime("%Y%m%d-%H%M%S")
    while _job_dir(ctx, job_id).exists():
        time.sleep(0.2)
        job_id = time.strftime("%Y%m%d-%H%M%S")

    job_folder = _job_dir(ctx, job_id)
    job_folder.mkdir(parents=True, exist_ok=True)
    status_path = job_folder / "status.json"
    job_path = job_folder / "job.json"

    job = {
        "job_id": job_id,
        "created_at": _now(),
        "target": target,
        "main_model": str(files["main_model"] or ""),
        "diff_model": str(files["diff_model"] or ""),
        "main_config": str(files["main_config"] or ""),
        "diff_config": str(files["diff_config"] or ""),
        "extra_models": extras,
        "backup": _as_bool(values.get("backup"), True),
        "write_dtype_keys": _as_bool(values.get("write_dtype_keys"), True),
        "device": device,
        "lang": lang,
        "status_path": str(status_path),
    }
    _write_json(job_path, job)
    _write_json(
        status_path,
        {
            "job_id": job_id,
            "state": "queued",
            "stage": _t(lang, "stage.queued"),
            "percent": 0,
            "message": "",
            "target": target,
            "device": device,
            "updated_at": _now(),
        },
    )

    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"

    log_path = job_folder / "converter.log"
    try:
        with open(log_path, "ab") as log_file:
            process = subprocess.Popen(
                [str(python), "-X", "utf8", str(converter), "--job", str(job_path)],
                cwd=str(job_folder),
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=environment,
                creationflags=_DETACHED,
                close_fds=True,
            )
    except OSError as exc:
        raise RuntimeError(_t(lang, "start.spawn_fail", exc=exc)) from exc

    _merge_status(
        status_path,
        job_id=job_id,
        state="running",
        stage=_t(lang, "stage.started"),
        percent=1,
        pid=process.pid,
        target=target,
    )
    ctx.config["last_job"] = job_id
    ctx.save_config()

    names = [Path(item).name for item in (files["main_model"], files["diff_model"]) if item]
    direction = _t(lang, "start.direction.fp16" if target == "fp16" else "start.direction.fp32")
    device_label = _t(lang, f"device.{device}")
    files_text = ", ".join(names) or _t(lang, "start.no_files")
    return "\n".join(
        [
            _t(lang, "start.done", job=job_id),
            _t(lang, "start.target", target=target, direction=direction),
            _t(lang, "start.device", device=device_label),
            _t(lang, "start.files", files=files_text),
            _t(lang, "start.interpreter", python=python),
            "",
            _t(lang, "start.note"),
        ]
    )


@plugin.action("status")
def status(ctx: PluginContext, values: dict[str, Any]) -> str:
    lang = _lang(values or {}, ctx)
    ctx.config["lang"] = lang
    ctx.save_config()
    job_id, error = _resolve_job_id(values.get("job_id"), ctx, lang)
    if not job_id:
        if error:
            return error
        return _t(lang, "status.none")

    folder = _job_dir(ctx, job_id)
    if not folder.is_dir():
        return _t(lang, "status.no_job", job=job_id)

    data = _read_json(_status_path(ctx, job_id))
    if not data:
        return _t(lang, "status.no_state", job=job_id)

    state = str(data.get("state") or "unknown")
    lines = [
        _t(lang, "status.header", job=job_id),
        _t(lang, "status.state", state=_state_label(lang, state), percent=data.get("percent", 0)),
        _t(lang, "status.stage", stage=data.get("stage", "")),
    ]

    if state in ("queued", "running") and not _pid_alive(int(data.get("pid") or 0)):
        age = _seconds_since(data.get("updated_at"))
        if age > 20:
            lines.append(_t(lang, "status.dead"))
        else:
            lines.append(_t(lang, "status.starting"))

    actual_device = str(data.get("device") or "")
    if actual_device:
        vendor = str(data.get("vendor") or "")
        if actual_device == "cpu":
            device_text = "CPU"
        elif vendor == "nvidia":
            device_text = "NVIDIA GPU"
        elif vendor == "amd":
            device_text = "AMD GPU"
        else:
            device_text = "GPU"
        lines.append(_t(lang, "status.device", device=device_text))

    message = str(data.get("message") or "").strip()
    if message:
        lines.append(message)

    files = data.get("files") or []
    if files:
        lines.append("")
        for item in files:
            if not isinstance(item, dict):
                continue
            name = Path(str(item.get("file") or "")).name
            if item.get("skipped"):
                source = Path(str(item.get("source") or name)).name
                lines.append(_t(lang, "status.skip", source=source, reason=item.get("reason")))
            else:
                source = Path(str(item.get("source") or name)).name
                lines.append(
                    _t(
                        lang,
                        "status.file",
                        source=source,
                        name=name,
                        precision=_describe_precision(item),
                        n=item.get("converted"),
                        size=item.get("size_mb"),
                    )
                )
    for note in data.get("configs") or []:
        lines.append(_t(lang, "status.config", note=note))

    output = _tail(folder / "converter.log", 900)
    if output and state != "done":
        lines.extend(["", _t(lang, "status.log"), output])
    return "\n".join(lines)


@plugin.action("cancel")
def cancel(ctx: PluginContext, values: dict[str, Any]) -> str:
    lang = _lang(values or {}, ctx)
    ctx.config["lang"] = lang
    ctx.save_config()
    job_id, error = _resolve_job_id(values.get("job_id"), ctx, lang)
    if not job_id:
        if error:
            return error
        return _t(lang, "cancel.none")

    data = _read_json(_status_path(ctx, job_id))
    if not data:
        return _t(lang, "cancel.no_job", job=job_id)

    state = str(data.get("state") or "")
    if state in ("done", "error", "cancelled"):
        return _t(lang, "cancel.finished", job=job_id, state=_state_label(lang, state))

    pid = int(data.get("pid") or 0)
    if not pid or not _pid_alive(pid):
        _merge_status(
            _status_path(ctx, job_id),
            state="cancelled",
            stage=_t(lang, "stage.cancelled"),
            message=_t(lang, "cancel.msg_self_exit"),
            finished_at=_now(),
        )
        return _t(lang, "cancel.dead", job=job_id)

    try:
        completed = subprocess.run(
            [_taskkill_path(), "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            creationflags=_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(_t(lang, "cancel.kill_fail", exc=exc)) from exc

    if _pid_alive(pid):
        detail = (completed.stderr or completed.stdout or "").strip()
        suffix = _t(lang, "cancel.detail", detail=detail) if detail else ""
        raise RuntimeError(_t(lang, "cancel.still_running", pid=pid, detail=suffix))

    _merge_status(
        _status_path(ctx, job_id),
        state="cancelled",
        stage=_t(lang, "stage.cancelled"),
        message=_t(lang, "cancel.msg_user"),
        finished_at=_now(),
    )
    return _t(lang, "cancel.done", job=job_id, pid=pid)


# ===================================================== 实时 / 文件浏览 / 复制
#
# 页面用到的三个辅助动作：live（实时进度）、browse（列出盘符与目录）、
# copyin（把别的盘的文件复制到插件数据目录，避免跨盘路径过长或权限问题）。


def _drives() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    if os.name == "nt":
        for letter in "CDEFGHIJKLMNOPQRSTUVWXYZAB":
            root = Path(f"{letter}:\\")
            try:
                if root.exists():
                    items.append({"label": f"{letter}:", "path": str(root)})
            except OSError:
                continue
    else:
        items.append({"label": "/", "path": "/"})
    home = Path.home()
    if home.is_dir():
        items.append({"label": "~", "path": str(home)})
    return items


def _browse_payload(lang: str, raw: Any, mode: str) -> dict[str, Any]:
    target = _as_path(raw) or Path.home()
    try:
        target = target.resolve()
    except OSError:
        pass
    if not target.exists():
        fallback = target.parent if target.parent.exists() else Path.home()
        return {
            "path": str(fallback),
            "entries": [],
            "drives": _drives(),
            "error": _t(lang, "browse.missing", path=str(target)),
        }
    if target.is_file():
        target = target.parent
    entries: list[dict[str, Any]] = []
    try:
        children = sorted(target.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
    except OSError as exc:
        return {"path": str(target), "entries": [], "drives": _drives(), "error": _t(lang, "browse.denied", error=str(exc))}
    for child in children:
        try:
            is_dir = child.is_dir()
            if not is_dir and mode == "dir":
                continue
            stat = child.stat()
            entries.append(
                {
                    "name": child.name,
                    "path": str(child),
                    "dir": is_dir,
                    "size": 0 if is_dir else int(stat.st_size),
                    "mtime": int(stat.st_mtime),
                }
            )
        except OSError:
            continue
        if len(entries) >= 500:
            break
    return {"path": str(target), "entries": entries, "drives": _drives(), "error": ""}


@plugin.action("browse")
def browse(ctx: PluginContext, values: dict[str, Any]) -> dict[str, Any]:
    lang = _lang(values or {}, ctx)
    mode = str(values.get("mode") or "file").strip().lower()
    return _browse_payload(lang, values.get("path"), "dir" if mode == "dir" else "file")


@plugin.action("copyin")
def copyin(ctx: PluginContext, values: dict[str, Any]) -> dict[str, Any]:
    lang = _lang(values or {}, ctx)
    source = _as_path(values.get("path"))
    if source is None or not source.is_file():
        raise ValueError(_t(lang, "copyin.missing", path=str(source or "")))
    folder = ctx.data_dir / "files"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / source.name
    index = 1
    while target.exists():
        target = folder / f"{source.stem}-{index}{source.suffix}"
        index += 1
    try:
        shutil.copy2(source, target)
    except OSError as exc:
        raise RuntimeError(_t(lang, "copyin.failed", error=str(exc))) from exc
    return {"path": str(target.resolve()), "source": str(source), "size": target.stat().st_size}


@plugin.action("live")
def live(ctx: PluginContext, values: dict[str, Any]) -> dict[str, Any]:
    lang = _lang(values or {}, ctx)
    ctx.config["lang"] = lang
    ctx.save_config()
    job_id, _error = _resolve_job_id(values.get("job_id"), ctx, lang)
    if not job_id:
        return {
            "job_id": "",
            "state": "idle",
            "state_label": _t(lang, "live.idle"),
            "percent": 0,
            "stage": "",
            "running": False,
            "log": "",
        }
    folder = _job_dir(ctx, job_id)
    data = _read_json(_status_path(ctx, job_id))
    if not data:
        return {
            "job_id": job_id,
            "state": "unknown",
            "state_label": _t(lang, "live.idle"),
            "percent": 0,
            "stage": "",
            "running": False,
            "log": _tail(folder / "converter.log", 2000),
        }
    state = str(data.get("state") or "unknown")
    pid = int(data.get("pid") or 0)
    alive = _pid_alive(pid) if pid else False
    running = state in ("queued", "running") and (alive or _seconds_since(data.get("updated_at")) <= 20)
    return {
        "job_id": job_id,
        "state": state,
        "state_label": _state_label(lang, state),
        "percent": int(data.get("percent") or 0),
        "stage": str(data.get("stage") or ""),
        "running": running,
        "log": _tail(folder / "converter.log", 2000),
        "message": str(data.get("message") or ""),
    }


@plugin.on_disable
def on_disable(ctx: PluginContext) -> None:
    """禁用插件时结束仍在跑的后台任务，避免留下 python 进程。"""
    try:
        job_id = str(ctx.config.get("last_job") or "") or _latest_job(ctx)
    except Exception:  # noqa: BLE001
        return
    if not job_id:
        return
    try:
        data = _read_json(_status_path(ctx, job_id))
    except Exception:  # noqa: BLE001
        return
    if str(data.get("state") or "") not in ("queued", "running"):
        return
    pid = int(data.get("pid") or 0)
    if not pid or not _pid_alive(pid):
        return
    try:
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        _merge_status(
            _status_path(ctx, job_id),
            state="cancelled",
            stage="已结束",
            message="插件关闭时自动结束。",
        )
    except Exception:  # noqa: BLE001
        pass
