<!--
SPDX-FileCopyrightText: 2026 xhdlphzr
SPDX-License-Identifier: MIT
-->

# HarmoniaTextor

[![Stars](https://img.shields.io/github/stars/xhdlphzr/HarmoniaTextor)](https://github.com/xhdlphzr/HarmoniaTextor/stargazers)
[![Issues](https://img.shields.io/github/issues/xhdlphzr/HarmoniaTextor)](https://github.com/xhdlphzr/HarmoniaTextor/issues)
[![PRs](https://img.shields.io/github/issues-pr/xhdlphzr/HarmoniaTextor)](https://github.com/xhdlphzr/HarmoniaTextor/pulls)
[![License](https://img.shields.io/badge/License-MIT-blue)](https://github.com/xhdlphzr/HarmoniaTextor/blob/main/LICENSE)
[![Repo Size](https://img.shields.io/github/repo-size/xhdlphzr/HarmoniaTextor)](https://github.com/xhdlphzr/HarmoniaTextor)
[![Ruff](https://img.shields.io/badge/ruff-passing-brightgreen)](https://github.com/xhdlphzr/HarmoniaTextor)
[![mypy](https://img.shields.io/badge/mypy--strict-passing-brightgreen)](https://github.com/xhdlphzr/HarmoniaTextor)
![Test Coverage](https://img.shields.io/badge/Test%20Coverage-100%25-brightgreen)
[![Project Status](https://img.shields.io/badge/Project%20Status-Active-brightgreen)](https://github.com/xhdlphzr/HarmoniaTextor)
[![English](https://img.shields.io/badge/English-README-007EC6)](https://github.com/xhdlphzr/HarmoniaTextor/blob/main/README.md)
[![汉语](https://img.shields.io/badge/汉语-README-007EC6)](https://github.com/xhdlphzr/HarmoniaTextor/blob/main/docs/README.zh.md)

神经符号古典音乐生成。大语言模型担任作曲家，而确定性的符号层（技法包、对位检查点、可插拔体裁框架）负责校验并把每一个决定落地为 MusicXML。

## 演示

由 HarmoniaTextor 依据莎士比亚**十四行诗第 18 首**（Sonnet 18）完整创作：**F大调钢琴奏鸣曲，《永恒之夏》**。

![F大调钢琴奏鸣曲，《永恒之夏》乐谱片段](../assets/ui.png)

- [试听音频（MP3）](../assets/Piano%20Sonata%20in%20F%20major%20Eternal%20Summer.mp3)
- [查看 MusicXML 乐谱](../assets/Piano%20Sonata%20in%20F%20major%20Eternal%20Summer.musicxml)

## 架构

```mermaid
flowchart TD
    Human["人工品鉴<br/>试听与意见"]

    subgraph UI["表现层"]
        Flask["Flask 品鉴台<br/>HTML / CSS / JS"]
        Desktop["pywebview 桌面外壳"]
    end

    subgraph App["应用服务层"]
        Workflow["工作流状态机<br/>草稿 → 已校验 → 送审 → 修订 → 定稿"]
        Service["CompositionService"]
    end

    subgraph Neuro["神经层"]
        Agent["LangChain 作曲家循环"]
        LLM["OpenAI 兼容对话模型"]
    end

    subgraph Symbolic["符号层"]
        Tech["25 个技法包"]
        Check["14 条检查点 + 体裁 profile"]
        Genres["可插拔体裁<br/>单曲 · 奏鸣曲 · 协奏曲 · 交响曲 · 声乐曲"]
    end

    Bridge["music21 ↔ MusicXML 桥"]
    Store["项目存储<br/>修订 · 主题 · 日志"]
    Export["渲染 / 导出<br/>MIDI · M4A · MusicXML"]

    Human --> UI
    UI --> Service
    Service --> Workflow
    Service --> Agent
    Agent --> LLM
    Agent -->|"工具调用"| Service
    Service --> Tech
    Service --> Check
    Service --> Genres
    Tech --> Bridge
    Check --> Bridge
    Check -->|"违规反馈"| Agent
    Service --> Store
    Service --> Export
```

## 功能

- 全自动作曲智能体：输入提示词点击生成后，ReAct 循环自动跑到底，把符号层违规回喂给模型直到通过。调式由智能体在提交主题时自行决定（大调/小调），之后用技法包发展旋律，保持节奏的层次感而不单调，并在逐小节编辑时加入装饰音、调整部分音、适当留白以增加呼吸感。标题也由智能体自行拟定（未拟定则用体裁名作标题）。
- 两阶段创作会话：Step 1 先规划全部乐器与各声部情感走向，Step 2 在**同一会话**中实际作曲；规划会实时显示并按作品保存。
- 独立检查 AI：符号层通过后，检查 AI 会开启**全新会话**审阅乐谱；打回时把具体意见交回**同一个创作会话**继续修改。评审结论与建议会实时显示在界面，并按作品保存。
- 会话达到模型上下文窗口的 90% 时自动压缩为结构化摘要并继续，不丢失目标与当前乐谱。
- 36 个古典音乐创作技法（模仿、倒影、模进、密接和应、回旋曲式……）。
- 15 条符号层对位检查点，按风格套件选择生效。
- 可插拔体裁：单曲、奏鸣曲、协奏曲、交响曲与声乐套曲（**实验功能**；仅声乐套曲可加人声）。
- 可插拔风格套件：内置巴洛克、古典主义、浪漫主义、印象派，并支持自定义规则/技法；创作提示、可用技法与生效规则都随所选风格变化。
- 乐器化声部：智能体在选主题之外还要选声部槽位与乐器，并可为同种乐器编写多个声部（如 `violin1`、`violin2`）。
- 人声声部：用 `set_lyrics` 标注原文、语言与 IPA；谱面显示原文与语言。中文/英文作品在可选 DiffSinger ONNX 模型存在时使用 DiffSinger（模型缺失时自动下载），其他语言或性能不足时回退到内置离线 FOF（共振峰波函数）歌手。**神经人声是实验功能**，可在 API 设置对话框中开关；关闭后所有作品都使用 FOF。
- 单页 Web 工作台：实时进度、随乐谱增长实时刷新的五线谱渲染（OpenSheetMusicDisplay，每个乐器各自一条谱表）、自动播放音频、定稿/提意见与导出。
- 全量快照修订模型，支持回退与审计日志。
- SQLite 作品数据库：`~/.harmonia_textor/history.db`。
- pywebview 原生桌面外壳。
- 导出 MusicXML、五线谱 PNG、M4A 与 MP3 到 `~/Downloads`；多乐章作品打包为一个zip 压缩包。
- 创作提示词输入框：Enter 换行，最多自动扩展到 13 行，超出后框内滚动。
- 界面完全离线：Alex Brush（OFL-1.1）与 OpenSheetMusicDisplay（BSD-3-Clause）本地内置，不请求网络字体或 CDN。

## 快速开始

需要 [uv](https://docs.astral.sh/uv/) 与 Python 3.14+。

```console
uv sync --group dev
uv run pytest
uv run ht                     # 原生桌面窗口
```

`ht` 启动 pywebview 桌面壳，已作为核心依赖，Windows 与 macOS 上开箱即用。Linux 需要先安装 Qt WebEngine 后端：`uv sync --extra desktop --group dev`。

## 存储

作品、乐章、修订、主题与日志统一存放在 SQLite 数据库 `~/.harmonia_textor/history.db`（可用 `HARMONIA_DATA` 覆盖目录）。导出文件也在该目录旁生成。

## API 配置

作曲家智能体读取 `~/.harmonia_textor/config.json`，可在桌面界面点击右上角齿轮按钮编辑：

```json
{
  "base_url": "https://api.openai.com/v1",
  "api_key": "",
  "model": "gpt-4o-mini",
  "context_window": 200
}
```

创作 AI 与独立的检查 AI 共用同一个接口。

配置优先级：显式参数 > 该配置文件 > 环境变量 `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` > 内置默认值。

DeepSeek 接口（`api.deepseek.com`）会显式关闭思考模式：该接口在思考模式下会拒绝强制工具调用，并要求在后续请求中回传 `reasoning_content`，而本项目使用的 OpenAI 兼容客户端并不支持这一点。作曲家会在乐章还是空谱时强制调用工具，因此关闭思考模式才能让流程稳定且响应及时。

## 音频后端

M4A/MP3 导出依赖 [FluidSynth](https://www.fluidsynth.org/)、General MIDI 音色库与 `ffmpeg`。软件**首次启动时会自动在后台把这三者下载到 `~/.harmonia_textor/vendor`**，因此新机器无需手工配置即可播放与导出音频；下载失败也只是音频不可用。设置环境变量 `HARMONIA_SOUNDFONT` 可指定自定义 `.sf2`/`.sf3`。试听台用 OpenSheetMusicDisplay 实时渲染五线谱，并可导出 PNG，无需服务端制谱器。

## 人声后端（DiffSinger）

中文与英文的人声声部在有 DiffSinger ONNX 模型、且机器 CPU 核心数不少于 `HARMONIA_DIFFSINGER_MIN_CORES`（默认 4）时使用 DiffSinger。**整个声乐套曲都是实验功能**，包括记谱、歌词与合成；神经人声只是其中一个实验部分。API 设置对话框中有“神经人声（实验性声乐套曲）”开关；关闭后所有作品的人声都使用内置 FOF 歌手。这里不是“首次启动标记”，而是**每次启动都检查模型文件是否存在，缺哪个就在后台下载哪个**：三个适合个人电脑的模型放在 `~/.harmonia_textor/diffsinger`（合计约 1.47 GB），中文 OpenCpop 模型来自 [DiffSinger-ONNX-Infer](https://github.com/HighCWu/DiffSinger-ONNX-Infer)，英文 [Tiger](https://github.com/spicytigermeat/tiger_diffsinger) 声库，以及**中英双语男声** [Ameko Kero](https://github.com/theaimeltus/DiffSinger-Ameko-Kero-Legacy-Archive-) 声库。中文声部和平均音高约 E4 以下的英文声部使用 Ameko Kero，较高的英文声部使用 Tiger；设置 `HARMONIA_DIFFSINGER_MALE_MAX_MIDI=127` 可让所有英文声部都用男声。下载完成前、其他语言或推理失败时会自动回退到内置离线 FOF 歌手，保证人声声部不会静音。

- `HARMONIA_DIFFSINGER=off` 完全关闭 DiffSinger，默认 `auto`。
- `HARMONIA_DIFFSINGER_DIR` 覆盖模型目录；`HARMONIA_DIFFSINGER_MIN_CORES` 调整 CPU 门槛。
- `HARMONIA_DIFFSINGER_MALE_MAX_MIDI` 调整男/女声分界（默认 64；设为 127 即所有英文都用男声）。
- `HARMONIA_DIFFSINGER_STEPS` 与 `HARMONIA_DIFFSINGER_SPEAKER` 可调整英文 Tiger 音色（扩散步数默认 12，越大越慢通常越干净；speaker 默认 `tiger_fresh`）。
- 歌词会按存储的原文转换为模型音素（中文用拼音，英文用 Tiger 词典，Ameko Kero 使用启发式回退）。Tiger 声库仅限个人/非商业使用并需要署名，详见其包内 `extra/LICENSE.md`；Ameko Kero 按 UFR Millefeuille 条款免费使用（禁止售卖/交易/用于 AI 训练），详见包内许可证；OpenCpop 模型仅建议科研/个人使用。

## 质量门禁

CI 在 Ubuntu 上执行完整门禁。本地运行：

```console
uv lock --check
uv run reuse lint
uv run pytest
uv run ruff check .
uv run mypy --strict .
uv run ruff format --check .
uv run ruff check --select D .
```

`uv run pytest` 已固定 `--cov=src --cov=app --cov-report=term --cov-fail-under=100`，直接运行即完成覆盖率门禁。

## Docker

```console
sh scripts/docker-build.sh            # 或：pwsh scripts/docker-build.ps1
sh scripts/docker-run.sh              # 访问 http://localhost:5000
sh scripts/docker-push.sh ghcr.io/<user>/harmoniatextor:latest
```

PowerShell 版本与 shell 脚本并列放在 `scripts/` 目录。

## 桌面打包

PyInstaller 打包由跨平台的 `HarmoniaTextor.spec` 描述：

```console
uv sync --extra desktop --group dev
uv run --no-sync pyinstaller --noconfirm --clean HarmoniaTextor.spec
```

发布时，CD 会在 Windows、macOS 与 Ubuntu 上分别构建，并以每卷 1 GiB 的分卷上传到 GitHub Release。Windows 使用 `assets/Franx.ico`，macOS 使用 `assets/Franx.icns`，Linux 使用默认图标。

## 许可证

MIT，见 [`LICENSES/MIT.txt`](../LICENSES/MIT.txt)。`assets/` 下的图标使用 CC-BY-NC-ND-4.0。首次启动下载的音频后端组件保留各自许可证（ffmpeg、FluidSynth 与 GeneralUser GS 音色库）；可选的 DiffSinger 声库也保留各自许可证（Tiger 仅限个人/非商业并需署名；Ameko Kero 按 UFR Millefeuille 条款免费使用；OpenCpop 模型建议科研/个人使用）。
