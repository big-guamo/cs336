# CS336 A1 / A5 本地环境（macOS）

Stanford CS336（Spring 2026 版本）Assignment 1: Basics 与 Assignment 5: Alignment 的本地开发环境。
机器：Mac mini M4（10 核 / 16GB / macOS 27，无 CUDA，可用 MPS）。

> 这份文档讲的是**本机 macOS** 的搭法。在公司 Linux/B200 上怎么跑见 [README.md](README.md)。

## 目录

```
cs336/
├── assignment1-basics/          # A1: tokenizer / transformer / optimizer / training loop
│   ├── cs336_basics/            # 你的实现写在这里
│   ├── tests/                   # 46 个测试，通过 tests/adapters.py 接入你的实现
│   ├── data/                    # 数据集（2.5GB，未纳入 git）
│   └── .venv/                   # torch 2.11.0
├── assignment5-alignment/       # A5: GRPO / DPO / reward modeling
│   ├── cs336_alignment/         # 你的实现写在这里
│   ├── tests/                   # 26 个测试 + 本地 fixtures（Llama-3 tokenizer、tiny-gpt2）
│   └── .venv/                   # torch 2.10.0 + transformers 5.7.0
└── scripts/
    ├── check_env.sh             # 环境自检（版本 + 测试基线）
    ├── download_a1_data.sh      # 串行下载（带续传）
    ├── download_owt.sh          # OWT 下载 + sha256 校验 + gunzip
    ├── setup_gpu.sh             # Linux GPU 机器一键装环境
    └── hf_parallel_dl.py        # 多线程分块下载（hf-mirror 单连接被限速时用）
```

两个作业目录已经**去掉了各自的 `.git`**，现在整个 `cs336/` 是一个 git 仓库，
上游版本记录在 README 里。A1/A5 的代码改动都在这个仓库里统一提交。

## 解释器与虚拟环境

| 项目 | 说明 |
| --- | --- |
| Python | 3.12.16（python-build-standalone，装在 `~/opt/cpython-3.12.16`，软链到 `~/.local/bin/python3.12`） |
| 包管理 | uv 0.13.14（`~/.local/bin/uv`） |
| venv | 每个仓库一个 `.venv`，由 uv 管理 |

两个作业的 Python 约束不同，所以**不要共用一个环境**：A1 要求 `>=3.12,<3.14`，A5 要求 `>=3.12,<3.13`。
`uv.lock` 和 `pyproject.toml` 都保持上游原样，没有改动。

## 常用命令

```bash
# 在对应仓库目录下执行
uv run pytest                      # 跑全部测试
uv run pytest tests/test_model.py -x -q
uv run python your_script.py
source .venv/bin/activate          # 或者直接激活后用普通 python
```

当前基线（实现前，全部是 `NotImplementedError`）：

- A1：`46 failed, 2 skipped`（约 19s，含 BPE 速度测试的超时跳过）
- A5：`26 failed`

只要数目对得上，就说明环境没问题，剩下的是写代码。

## 网络 / 镜像（重要）

这台机器的网络情况比较特殊：

- 系统级代理 `127.0.0.1:7892` 对外网很慢（约 30–200 KB/s）；
- **uv 会读取 macOS 系统代理**，而 `curl` 不会，所以同一个地址两边速度可能差 10 倍以上；
- `pypi.org`、`download.pytorch.org` 直连不通，只能走代理；
- `hf-mirror.com` 直连可用，但大文件会被限速到 ~250 KB/s；
- GitHub 直连很快（~11 MB/s），但 release 资源（`release-assets.githubusercontent.com`）只有 ~340 KB/s。

依赖已经装好，所以日常 `uv run` **不会联网**（锁文件与 pyproject 一致时 uv 直接复用）。
但如果要新增依赖或重新 `uv sync`，建议临时用清华镜像：

```bash
unset http_proxy https_proxy all_proxy
UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple uv sync --frozen
```

⚠️ 不要手改 `uv.lock` 里的 URL：那会让 uv 认为锁文件过期，之后每次 `uv run` 都触发重新解析，
而重新解析会去访问 `download.pytorch.org`（A5 的 Linux CUDA torch 索引），在这台机器上会卡住或失败。

## 数据

A1 需要 TinyStories 与 OpenWebText 子集，下载到 `assignment1-basics/data/`（在顶层 `.gitignore` 里排除，不进 git）。

| 文件 | 大小 | 状态 |
| --- | --- | --- |
| `TinyStoriesV2-GPT4-train.txt` | 2.23 GB | ✅ 已下载并校验 |
| `TinyStoriesV2-GPT4-valid.txt` | 21 MB | ✅ 已下载并校验 |
| `owt_valid.txt` | 277 MB | ✅ 已下载并校验 |
| `owt_train.txt` | ~11 GB（4.59 GB gz） | ❌ 未下载，见下 |

下载源用的是 `hf-mirror.com`（HF 官方域名直连不通），脚本会拿 HF API 里的 LFS sha256 校验：

```
TinyStoriesV2-GPT4-train.txt  6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443
TinyStoriesV2-GPT4-valid.txt  6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d
owt_valid.txt.gz              bc73db5da2f19c360836b9c8a88094e13346ec83798c2f40060be39135768c80
owt_train.txt.gz              b19ae88cfbc4016b304c348522455fe38ebac48fffed955adcc7191a89e38ccf
```

注意 HF 的 `ETag` 响应头**不是**文件 sha256，校验要用 API 的 `lfs.oid`。

### owt_train 为什么没下

`hf-mirror.com` 对 `owt_train.txt.gz` 会 302 到 `cas-bridge.xethub.hf.co`（HF 的 Xet 存储），
这个域在下载约 2.5 GB 后限速到 ~1 KB/s，实测 30 秒只拿到 32 KB，等于下不动。
其余三个文件都很快（合计约 2.5 GB）。

想补齐的话，等限速恢复后重跑即可（脚本支持断点续传 + 校验）：

```bash
./scripts/download_owt.sh
```

在限速恢复前，BPE 的 OWT 对比实验可以先用 `owt_valid.txt`，或者从 TinyStories 里切一段代替。

A5 的数据集（GSM8K、HH、MMLU、AlpacaEval）已经随仓库自带，不需要额外下载。

## 硬件注意事项

- 没有 CUDA。A1 的小规模实验可以在 CPU/MPS 上跑，但 16GB 内存 + 消费级带宽，
  按 handout 的 TinyStories 配置（约 3.3 亿 token）训练会非常慢，建议先调小 `batch_size` / `max_steps` 验证流程。
- A5 的 GRPO 训练依赖 vLLM + flash-attn（只有 Linux/CUDA），本地只能跑单元测试。
  真正训练建议按 handout 用 Modal（仓库里有 `cs336_alignment/modal_utils.py`）。
- MPS 对部分算子（如 `torch.compile`、某些 attention 实现）支持有限，遇到奇怪的数值/报错可以先切到 CPU 对比。
