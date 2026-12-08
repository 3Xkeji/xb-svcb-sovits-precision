# So-VITS 模型精度转换（XB-SVCB 插件）

把 So-VITS-SVC 的 `model.pth`、`diff_model.pt`（以及 `kmeans_*.pt`）和它们的
`config.json` / `config.yaml` 一起在 **fp32 与 fp16 之间双向切换**：

- **fp32 -> fp16**：省显存、加载更快；
- **fp16 -> fp32**：换回高精度，便于继续训练或排查精度问题。

只支持这两个精度，不再提供 bf16。

原脚本只能在本机命令行里跑；这个插件把它搬进 XB-SVCB 的插件中心：选目录、
选目标精度、点按钮、看进度，转换在独立后台进程里完成，关掉页面也不会中断。

## 语言 / Language

插件页右上角可以切换 **中文 / English / 日本語**，切换后立即生效，并会记住上次的选择
（存在插件配置的 `lang` 里）。

- 页面文案（字段标签、帮助、按钮、结果区固定文字）由 Python 动作 `ui` 按当前语言返回，
  页面本身不含业务文案；
- `probe_env` / `start` / `status` / `cancel` 的返回消息、报错与状态阶段也会按同一种语言输出，
  每个动作都接受 `values.lang`（`zh` / `en` / `ja`，缺省 `zh`）；
- 清单里的插件名 / 描述 / 字段标签保持中文，因为宿主插件中心不随页面语言实时切换。

## 操作步骤（照着点）

1. 插件中心启用本插件（先开插件总开关）；
2. 打开插件页，**模型目录**填模型文件夹（里面有 `model.pth`、`config.json`）；
3. **目标精度**选 `fp16`（省显存）或 `fp32`（高精度）；
4. **计算设备**保持“自动”即可（见下节）；
5. 点 **环境自检**，显示 ✅ 解释器 + torch 版本就说明能跑；
6. 点 **开始转换**，会返回任务号；点 **查看进度** 直到“已完成”；
7. 去模型目录看结果：`model_fp16.pth` / `model_fp32.pth`，配置已同步改写。

中途想停就点 **取消任务**；转换在后台跑，关掉页面不会中断。

## 计算设备（CPU / N 卡 / A 卡）

页面可选 **自动 / CPU / NVIDIA（CUDA）/ AMD（ROCm）**。

先说清楚：精度转换主要是**读盘、改 dtype、写盘**，瓶颈在硬盘，**GPU 不会更快**。
显卡加速只是把 dtype 转换那一步放到显卡上；显存不足会自动退回 CPU，并在进度里提示。

要用显卡的前提是解释器里的 torch 是对应版本：

```bat
:: N 卡
G:\XB-SVCB\.venv-svc\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
:: A 卡
G:\XB-SVCB\.venv-svc\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/rocm6.2
```

现在自带 venv 都是 `+cpu` 版，所以选显卡会提示装对应版本；「环境自检」会显示当前情况。

## 双向转换怎么用

选目标精度就行，源精度由插件自己判断：

| 目录里有什么 | 目标 | 输出 |
| --- | --- | --- |
| `model.pth`（fp32） | fp16 | `model_fp16.pth` |
| `model_fp16.pth`（上次转的） | fp32 | `model_fp32.pth` |
| `model.pth`（fp16） | fp32 | `model_fp32.pth` |

- 源文件既可以是原始的 `model.pth` / `diff_model.pt`，也可以是上一次转换得到的
  `model_fp16.pth` / `model_fp32.pth`；有原始文件时优先用原始文件。
- 输出名会先去掉旧的 `_fp16` / `_fp32` 后缀再拼目标精度，所以不会出现
  `model_fp16_fp32.pth` 这种叠加名。
- 源文件已经是目标精度（文件名带 `_fp16` 却还要转 fp16）时会直接跳过，不会原地
  覆盖源文件。
- 进度里会显示每个文件的实际方向，例如 `model.pth -> model_fp16.pth：fp32 -> fp16`。

## 为什么不是“一个函数直接转”

宿主每次执行 Python 动作都会新起一个 Worker，**单次调用硬限制 30 秒**，而且
Worker 运行时是 `G:\XB-SVCB\.venv-plugins`（只有标准库和插件 SDK，**没有
torch**）。所以插件本身只做三件事：

1. 找到带 torch 的解释器（默认就是 XB-SVCB 自带的 `.venv-svc`）；
2. 用这个解释器在后台启动 `converter.py`；
3. 读 `status.json` 汇报进度、必要时结束进程。

真正加载权重的是 `converter.py`，它在 `.venv-svc` 里跑，能用 torch，
也不受 30 秒限制。

## 文件

```text
xb-svcb-sovits-precision/
├─ xb-svcb-plugin.json   清单（runtime = hybrid，页面入口 dist/frontend/index.html）
├─ plugin.py             宿主侧：探测解释器 / 启动 / 查询 / 取消 / 三语文案
├─ converter.py          后台侧：加载权重、转 dtype、改配置
├─ dist/frontend/index.html  与 .i18n-shared 一致的通用页面（语言切换）
└─ README.md
```

## 安装

方式一（推荐）：插件目录里执行过 `npm run pack` 的话，得到
`xb-svcb-sovits-precision.xbplugin`，在“插件中心 → 安装本地插件包”选中它。

方式二（开发）：把整个目录复制到插件中心的“开发目录”下，刷新列表即可。

安装后插件默认关闭，需要先开插件总开关，再单独启用这个插件。

## 使用

1. 打开插件页面，填 **模型目录**（例如 `G:\So-VITS-SVC_天童爱丽丝`）；
2. 选 **目标精度**：`fp32` 或 `fp16`；
3. 点 **环境自检**，确认找到了带 torch 的解释器（会自动记下来）；
4. 点 **开始转换**，拿到任务号；
5. 点 **查看进度** 轮询，直到状态变成“已完成”。

转换结果写在原文件旁边：

```text
model.pth          -> model_fp16.pth     （目标 fp16）
model.pth          -> model_fp32.pth     （目标 fp32）
model_fp16.pth     -> model_fp32.pth     （反向转换）
diff_model.pt      -> diff_model_fp16.pt / diff_model_fp32.pt
config.json        -> 原地改写（先备份 config.json.bak）
config.yaml        -> 原地改写（先备份 config.yaml.bak）
```

之后在 XB-SVCB 里把模型指向新生成的 `*_fp16` / `*_fp32` 文件即可。注意：**配置和
权重必须一起换**。只改配置不转权重，`fp16_run: false` 会让加载器把 fp16 权重拷进
fp32 参数（能用，但和你预期的“真 fp32”不同）；只转权重不改配置，`fp16_run: true`
又会把模型 `.half()` 回去。

## 权限

| 权限 | 用途 |
| --- | --- |
| `python.execute` | 运行插件后端（宿主自动加入） |
| `filesystem.plugin` | 读取插件包内的 `converter.py` |
| `filesystem.data` | 写任务状态、日志、配置 |
| `process` | 启动/结束带 torch 的后台进程 |

权限只是声明和审计，不是系统沙箱；插件会读取你指定的模型目录并原地改写配置。

## 实现要点

- **解释器自动探测**：从 `sys.executable` 和插件目录往上找 `XB-SVCB.exe` /
  `.venv-svc`，依次尝试 `.venv-svc`、`.venv-vocal`、`.venv-rvc`、
  `tools\python312`，最后是 `sys.executable` 和 PATH 里的 `python`；
  第一个能 `import torch` 的胜出。页面里也可以手动填。
- **后台进程**：`DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP`，stdout 重定向到
  `%DATA%\jobs\<job>\converter.log`。
- **原子写入**：权重先写 `.tmp` 再 `os.replace`；配置同样，改坏了还能用 `.bak`。
- **配置按文本行改**：不 `safe_load` + `dump`，所以 YAML 注释、缩进、锚点都保留，
  diff 只有一行变化；原文件是 CRLF 就还是 CRLF，不会被换成 LF。
- **权重内嵌 config**：很多 So-VITS 权重自带 `"config"`，会一起改成目标精度。
- **dtype 覆盖**：fp16 / bf16 / fp32 / fp64 的浮点张量都会转，整型张量不动；
  源文件里是什么 dtype 会先统计再写进进度（例如 `fp32 -> fp16`）。
- **只碰 fp32 / fp16**：`half_type` / `amp_dtype` 只在目标为 fp16 时改成 `fp16`；
  目标 fp32 时保留原值，避免写进加载器不认识的非法值。
- **进度单调**：按文件数平均分配 4%–86%，配置阶段 88%，完成 100%，不会回退。
- **取消会留痕**：结束进程后把 `status.json` 标成「已取消」，不会一直显示「运行中」。

## 常见问题

**“没有找到带 torch 的 Python 解释器”**
填 `G:\XB-SVCB\.venv-svc\Scripts\python.exe`。如果这个 venv 不存在，用你自己的
conda / venv 里带 torch 的 `python.exe`。

**加载模型时报 `half_type` 非法**
目标 fp32 时插件不会再写 `half_type`；如果配置里原本是 `bf16`，手动改成 `fp16`
或删掉这一行即可。目标 fp16 时插件会写成 `fp16`。

**状态停在 1% 好几秒**
正常。后台进程要先把 torch 导进来（首次约 3–8 秒），之后才开始读写权重。

**提示“后台进程已不在运行”**
宿主或系统把子进程结束了（极少见）。日志在
`<数据目录>\plugin-data\com.xbsvcb.sovits-precision\jobs\<任务号>\converter.log`，
可以直接重跑一次。

**某个文件被跳过**
说明它已经是目标精度（文件名带 `_fp16` / `_fp32`），或者文件不存在。换另一个
源文件或改目标精度即可。

**转换完成但模型加载仍然报 dtype 不对**
把“同时转换 kmeans / cluster 权重”打开重跑，或者检查模型目录里是否还有别的
`.pth` / `.pt`（声码器、聚类）没转。

**想撤销配置改动**
`config.json.bak` / `config.yaml.bak` 是第一次改写前的原文，直接改回来即可。

## 创作者

**3X科技 · DeepSeek（AI 协作）**

---

## 更新记录

**1.5.2**

- 进程自结束：禁用插件时结束仍在运行的转换任务；
- 插件不会再在后台留下 python 进程。

**1.5.1（界面现代化）**

- 页面换成新的视觉样式：玻璃质感卡片、渐变主色、圆角 + 悬停反馈、更清晰的进度条与日志区；
- 功能与数据不变。

**1.5.0（实时进度 + 文件浏览 + 三语）**

- 新增实时进度面板：开始转换后自动刷新百分比/阶段，并滚动显示转换日志；
- 新增内置文件浏览器：可直接浏览任意盘符、选模型目录或 python.exe，支持“复制到插件”；
- 页面支持中文 / English / 日本語 切换；清单作者改为 3X科技 · DeepSeek（AI 协作）。

**1.4.0（中文 / English / 日本語）**

- 插件改为 hybrid：清单 `runtime` 为 `hybrid`、`frontend.entry` 指向 `dist/frontend/index.html`，
  页面使用 `.i18n-shared` 通用页；
- 新增 Python 动作 `ui`，按 `lang` 返回三语字段 / 动作 / 固定文案；
- 页面右上角可切换 **中文 / English / 日本語**，选择即时生效并记住；
- `probe_env` / `start` / `status` / `cancel` 的消息、报错与状态阶段按语言输出，
  `converter.py` 写进任务状态的阶段文字也同步本地化；
- 清单版本升到 1.4.0。

**1.3.2（支持 v1.0 合并运行时）**

- 新增 `runtimes/<stack>/Scripts/python.exe` 探测，并读取安装根目录的 `runtime.json`；
- v1.0 把 `.venv-svc` 等合并成 runtimes 后，也能找到带 torch 的解释器；
- 旧版 `.venv-svc` / `.venv-vocal` / `.venv-rvc` 继续作为回退。

**1.3.1（兼容 XB-SVCB 0.1.0 与 v1.0）**

- 清单保持旧版字段形状（不写 `python.environment`）：v1.0 默认就是 isolated，0.1.0 也不会遇到未知字段；
- 优先使用插件自己的 venv（`getattr(ctx, "python_executable", None)`），旧版没有该字段时自动退回扫描应用目录；
- 设备枚举沿用 CPU / NVIDIA / AMD，两个版本的 `normalize_device` 都认。

**1.2.0**

- 新增「计算设备」：自动 / CPU / NVIDIA（CUDA）/ AMD（ROCm）；
- 显卡只承担 dtype 转换，显存不足自动回退 CPU 并在进度里提示；
- 环境自检会显示有没有 N 卡、torch 是 CPU/CUDA/ROCm 版。

**1.1.1**

- 插件页和 README 补上「操作步骤」，照着点就能用。

**1.1.0**

- 只保留 fp32 / fp16，移除 bf16；目标精度支持双向互转，源文件可以是上一次转换
  得到的 `*_fp16` / `*_fp32` 文件，输出名不再叠加精度后缀。
- 取消任务后写回「已取消」状态，不再一直显示「运行中」。
- 主模型兜底识别优先 `g_*` / `generator*`，跳过 `d_*` / 判别器，避免转错文件。
- 配置改写兼容 CRLF，保留原换行符与行尾注释；目标 fp32 不再写 `half_type`。
- 进度改为单调递增；修正 `torch.load(weights_only=...)` 在旧版 torch 上的兼容性。
- 空目录、`"false"` 字符串开关等边界情况给出明确提示。

**1.0.0**

- 首版：fp32 / fp16 / bf16 单向转换。
