# CS336 A1 + A5

Stanford CS336（Spring 2026）**Assignment 1: Basics** 和 **Assignment 5: Alignment** 的个人练习仓库。

```
assignment1-basics/      # A1: BPE tokenizer / Transformer / AdamW / training loop
assignment5-alignment/   # A5: GRPO / DPO / reward modeling
scripts/                 # 数据下载、环境自检、GPU 机器一键装环境
SETUP.md                 # macOS 本机环境说明（uv、镜像、数据校验）
A1_START_HERE.md         # A1 新手路线图（按顺序做什么、怎么用测试）
```

两个作业各自有独立的 `pyproject.toml` + `uv.lock` + `.venv`（Python 版本约束不同，别混用）。
`assignment1-basics/data/`（TinyStories/OWT，2.5GB+）和 `.venv/` 被 `.gitignore` 排除，不进仓库。

## 上游版本

这两个目录是上游仓库的快照（嵌套 `.git` 已去掉，所有改动在本仓库里跟踪）：

| 目录 | 来源 | commit |
| --- | --- | --- |
| `assignment1-basics/` | [stanford-cs336/assignment1-basics](https://github.com/stanford-cs336/assignment1-basics) | `a158843b20107949f1a8d7df1b05cd33b9166712` |
| `assignment5-alignment/` | [stanford-cs336/assignment5-alignment](https://github.com/stanford-cs336/assignment5-alignment) | `c2734a2` |

想同步上游更新时，可以 clone 上游到临时目录后手工对比/合并。

## 本机（macOS）

见 [SETUP.md](SETUP.md)。

## 公司 Linux / B200

需要：NVIDIA 驱动、uv（脚本会自动装）。

```bash
nvidia-smi            # 先看驱动版本
./scripts/setup_gpu.sh   # 一键 sync 两个环境 + 校验 CUDA 可用
```

脚本做的事等价于：

```bash
# A1：torch 2.11.0（CUDA 13.0 轮子）→ 要求驱动 >= 580（CUDA 13.0）
cd assignment1-basics && uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# A5：GPU extra，torch 2.10.0+cu129（CUDA 12.9）→ 要求驱动 >= 575
cd assignment5-alignment
uv sync --extra gpu --no-install-package flash-attn   # flash-attn 是直接 URL 轮子，先跳过
uv sync --extra gpu
```

B200 是 sm_100（Blackwell），CUDA 12.8+ 才支持，上面两个版本都满足。如果公司机器的驱动低于
上面要求，得换对应的 CUDA 轮子（A1 是纯 PyPI torch，可换 cu12x 构建；A5 的 cu129 索引在
`pyproject.toml` 的 `[[tool.uv.index]]` 里）。

⚠️ A5 的 `pyproject.toml` 把 `[tool.uv] environments` 限定为 `darwin-arm64` 和
`linux-x86_64`：如果 GPU 机器是 ARM Linux（Grace 之类），`uv sync` 会直接报不支持该平台，
需要先把 `linux-x86_64` 那一行改成对应架构再重新 `uv lock`。

### 数据

A1 的数据不在仓库里，到新机器后重下：

```bash
# 公司网络一般直连 HF 就行
HF_ENDPOINT=https://huggingface.co ./scripts/download_a1_data.sh
HF_ENDPOINT=https://huggingface.co ./scripts/download_owt.sh   # owt_train 4.6GB，按需
```

A5 的数据（GSM8K / HH / MMLU / AlpacaEval）和测试 fixture 都在仓库里，clone 下来就能用。

### 快速自检

```bash
cd assignment1-basics && uv run pytest    # 实现前：46 failed, 2 skipped
cd assignment5-alignment && uv run pytest # 实现前：26 failed
```

全部是 `NotImplementedError` 就是环境正常。
