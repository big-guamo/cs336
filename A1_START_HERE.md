# A1 从零开始（新手版路线图）

> 目标文件：`assignment1-basics/cs336_assignment1_basics.pdf`（下称 handout）。
> 我按 handout 章节和测试文件对应好了顺序，照着从上往下做。

## 0. 先弄清规则

- **这是"从零实现"作业**：所有组件都要自己写。允许用 `torch.nn.Parameter`、`torch.nn` 里的容器类
  （`Module`/`ModuleList`/`Sequential` 等）、`torch.optim.Optimizer` 基类，以及 PyTorch 的其它张量算子；
  **不能**用 `torch.nn` 里的层/函数（如 `Linear`、`MultiheadAttention`、`F.cross_entropy`、`F.softmax`）
  和 `torch.optim` 里的现成优化器。
- **代码写在哪**：`cs336_basics/` 下面随便建文件。`tests/adapters.py` 是胶水层——把测试要调用的函数
  接到你的实现上，**不要在 adapters 里写逻辑**。`tests/` 下行测试文件和快照**不要改**。
- **提交**：`writeup.pdf`（handout 里的问答题）+ 用 `make_submission.sh` 打的 `code.zip`。
- **AI 政策（handout 第 1 页）**：AI 不能替你实现任何部分。我可以当助教——讲概念、解释报错、
  陪你 debug、检查你的思路；但具体代码要你自己写。

## 1. 你需要的前置知识（缺的先补）

| 需要 | 程度 | 去哪补 |
| --- | --- | --- |
| Python | 函数、类、dict/list、文件读写、迭代、`bytes` 和 `str` 的区别 | 会写小脚本就行 |
| 数学 | softmax、矩阵乘法、链式法则、指数/余弦 | 大概懂概念即可，公式 handout 里都有 |
| PyTorch | Tensor 形状/广播、autograd、`nn.Module`、`forward`/`backward`、optimizer | 官方教程 "Learn the Basics" 约 1 小时 |
| 直觉 | Transformer 长什么样 | 3Blue1Brown 神经网络系列前 3 集，或课程 Lecture 1–4 |

**最重要的一条：shape 意识。** 每写一个函数之前，先在纸上写下输入输出形状。
A1 里 90% 的报错最后都追到 shape / 广播上。

## 2. 仓库怎么运作（这是上手的关键）

1. 所有测试现在都失败（`NotImplementedError`），这是正常的起点。
2. 一个测试 = 一份"规格说明"。流程永远是：

   ```bash
   cd assignment1-basics
   uv run pytest tests/test_model.py::test_linear -q     # 1. 跑单个测试
   # 2. 看它报什么，去 handout 找对应小节
   # 3. 在 cs336_basics/ 里写你的实现，在 adapters.py 里接上
   # 4. 再跑，直到变绿
   ```

3. `tests/_snapshots/` 和 `tests/fixtures/` 里存着参考实现算好的输出，所以测试通过≈你的实现正确。
4. `uv run pytest` 默认在 CPU 上跑测试（测试会强制搬到 CPU），你**自己写的训练实验**才用 MPS。

## 3. 推荐顺序（照着表格从上往下）

| # | Handout 章节 | 实现/任务 | 对应测试 | 说明 |
| --- | --- | --- | --- | --- |
| 1 | 2.1–2.2 | `unicode1`、`unicode2` 两道问答题 | 无（写进 writeup） | 热身，在 `uv run python` 里试 `chr(0)`、`"牛".encode("utf-8")` |
| 2 | 2.4 | `train_bpe` | `tests/test_train_bpe.py`（3 个） | 第一个硬骨头：先过 `test_train_bpe`（正确性），再看 `test_train_bpe_speed`（1.5 秒内） |
| 3 | 2.6 | `get_tokenizer`（Tokenizer 类） | `tests/test_tokenizer.py`（20+ 个） | 编解码、特殊 token、tiktoken 对照 |
| 4 | 3.3 | `linear`、`embedding` | `test_model.py::test_linear/test_embedding` | 只准用 `Parameter`，前向自己写 |
| 5 | 3.4.1–3.4.2 | `rmsnorm`、`swiglu`（positionwise feedforward） | `test_model.py::test_rmsnorm/test_swiglu` | 注意数值稳定性（upcast 到 float32） |
| 6 | 3.4.3 | `rope` | `test_model.py::test_rope` | 相对位置编码，公式在 handout 里 |
| 7 | 3.4.4 | `softmax` → `scaled_dot_product_attention` | `test_nn_utils.py::test_softmax_matches_pytorch`、`test_model.py::test_scaled_dot_product_attention` | softmax 先减最大值 |
| 8 | 3.4.5 | `multihead_self_attention`（含 rope 版本） | `test_model.py::test_multihead_self_attention*` | 因果 mask 在 softmax 之前 |
| 9 | 3.5 | `transformer_block`、`transformer_lm` | `test_model.py::test_transformer_block/test_transformer_lm*` | 全部用你自己的层拼 |
| 10 | 3.5 | `transformer_accounting` | 无（问答） | 参数/FLOPs 计算，手算 |
| 11 | 4.1 | `cross_entropy` | `test_nn_utils.py::test_cross_entropy` | log-sum-exp 技巧 |
| 12 | 4.3 | `adamw` | `test_optimizer.py::test_adamw` | 注意 weight decay 的顺序（handout 26.0 特别强调了） |
| 13 | 4.4 | `learning_rate_schedule`（warmup + cosine） | `test_optimizer.py::test_get_lr_cosine_schedule` | |
| 14 | 4.5 | `gradient_clipping` | `test_nn_utils.py::test_gradient_clipping` | 全局 L2 norm，跳过无梯度参数 |
| 15 | 5.1 | `get_batch` | `test_data.py::test_get_batch` | `np.memmap` 读 token index |
| 16 | 5.2 | `save_checkpoint` / `load_checkpoint` | `test_serialization.py::test_checkpointing` | 连 optimizer 状态一起存 |
| 17 | 2.5 | `train_bpe_tinystories` | 无（产出文件） | 用你的 `train_bpe` 在 2.2GB 语料上训练，Mac 上会很慢，先确保前面测试全绿再跑 |
| 18 | 6 | 训练 TinyStories LM、生成、困惑度、OWT 对比 | 无（实验报告） | 按 handout 的 low-resource tip 调小规模 |

**经验节奏**：tokenizer（第 2–3 步）和模型（第 4–9 步）各占大头，第一次做别指望一两天完成。
先把第 1–16 步的测试全部点亮，再碰实验部分。

## 4. 今天就能做的三件事

1. `cd assignment1-basics`，打开 handout 第 2.1–2.2 节，做 `unicode1` / `unicode2` 两道小问。
2. 跑：

   ```bash
   uv run pytest tests/test_tokenizer.py -q
   ```

   看一遍失败栈，再打开 `tests/adapters.py` 里 `get_tokenizer` 的 docstring——
   它告诉你输入输出长什么样，这就是"规格"。
3. 读 handout 2.4 节 BPE 训练，拿 `tests/fixtures/corpus.en`（很小）在纸上手推前几轮合并：
   字节序列怎么变成 token、`vocab_size` 和 `special_tokens` 怎么计入、频率最高的 pair 怎么挑。
   想明白再写代码，比边写边调试快得多。

## 5. 容易踩的坑（提前知道能省很多时间）

- **别改 `tests/`、`tests/_snapshots/`、`pyproject.toml`、`uv.lock`**；锁文件一改 uv 会重新联网解析。
- 没实现完的测试报 `NotImplementedError` 是**预期行为**，不是环境坏了。
- BPE 的 `test_train_bpe_speed` 有 1.5 秒硬限制：先写对，再考虑用更省事的数据结构提速。
- 特殊 token 在训练和编码时都要先按它切分，别让它被拆成字节。
- 每次只跑一个测试，红了也只看这一个，改完再下一个，别一次跑全套然后被 46 个失败淹没。
- 每完成一个小里程碑就 `git add -A && git commit -m "..."` 一下，方便回退。
- 测试通过不等于写对了所有边界：可以在 `uv run python` 里再手测几个自己的例子。

## 6. 卡住时怎么问

带上这四样，我会更快帮到你：

1. 哪一节的哪道题 / 哪个测试名；
2. 你的代码在哪、关键几行是什么；
3. 完整报错和你的期望（期望什么、实际什么）；
4. 你已经试过什么。

概念、公式、报错、shape 推理、性能瓶颈分析——都可以问。
