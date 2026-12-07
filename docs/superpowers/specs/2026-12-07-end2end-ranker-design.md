# 端到端 Ranker + FiLM-CNN 设计

日期：2026-12-07
状态：待批准

## 意图

现在的 ranker 是 `sig(16) -> 16 -> 32 -> 16 -> softmax` 的 MLP。源程序 128 个时序 bin 先被压成 16 个统计量，再由 stage2 用 composition 标签单独训练，stage3 才和 CNN 联合微调。这带来三个问题：

1. ranker 看不到完整源时序，只能从手工统计量推断"像哪个 probe"。
2. ranker 的主要监督来自 composition 先验，不是翻译 loss，属于 off-policy。
3. stage2 用 hybrid 签名统计量标准化，stage3 换成 big 统计量，输入分布漂移。

目标是：**ranker 与翻译器共用一个训练循环、一个翻译 loss，ranker 直接读取完整源时序，用 attention 生成 probe 权重。**

## 目标

- 删除 stage1/2/3 分离，改为单循环端到端训练。
- ranker 拥有独立编码器，输入 `x (B, 8, T=128)`，不使用 16 维 sig。
- ranker 用 probe 作 query、src token 作 key/value 的 cross-attention 生成 `(B, L)` 权重。
- 每个 epoch 完整跑一遍 hybrid train，再完整跑一遍 big train。
- 保留 `identity`、`affine`、`scratch`、`uniform` 四个对照，加上 probe drop test 和噪声底。
- 删除旧 MLP ranker、stage 流水线、legacy demo 训练路径。

## 非目标

- 不改 `demo_loss` 公式。
- 不改 `ProgressCNN` 的卷积主干、FiLM 结构、残差 head。
- 不改 `data/` 层的 numpy/polars 产物格式。
- 不引入新数据集，不重新采集。
- 不做超参搜索。

## 反目标（即使跑通也算失败）

- ranker 权重塌成常数或均匀，且 drop test 无区分度。
- 端到端训练在 big held-out 上失败。参照 `experiments/cnn-film/20261208T_plan6d`（6 对）：`uniform`/`ranker` 均为 1.1627，`affine` 1.1551。门槛：`ranker` ≤ 1.1627 记持平，≤ 1.1551 记有效，> 1.1627 记失败。
- probe 权重熵不低于 `2.22`（`0.8·log16`），或 `drop_top_delta - drop_bottom_delta < 0.01`。
- 为了跑通而悄悄恢复 sig 输入或 composition 标签作为主监督。

## 约束

- 只有一对机器（`magi_tp -> magi_desktop`），静态条件 `cond` 是固定位移。
- big pairs 只有 26 对（17/3/6），hybrid 240 对（180/24/36）。pure 532 对只用于生成探针 npz 和 probe audit，不参与训练。
- probe 库 16 个，`T_m=32`；源序列 `T=128`。长度不同，cross-attention 天然处理。
- `data/` 目录不引入 torch 依赖。
- `experiments/` 继续 git-ignored。

## 方案

考虑过三条路：

**A. 共享编码器。** 一个 CNN 同时服务 ranker 和翻译器。参数最省，但两个目标会互相争夺特征，翻译 loss 可能把 probe 相关信息洗掉。

**B. 独立 ranker 编码器。** ranker 自带 CNN + attention，翻译器保持原样。多约 2 万参数，职责清晰，梯度直连。**已选。**

**C. 双 transformer。** 表达最强，但代码量最大，128 长度上未必赢 CNN，240+26 的样本量也偏小。

选 B 的理由：翻译器编码器学的是"dst 形状怎么变"，ranker 编码器学的是"哪条 probe 能解释这个程序"，两者语义不同，共享会互相干扰。

## 架构

```
x (B,8,128)
  ├─ RankerEncoder (独立 1D CNN)
  │    -> src tokens (B,128,32)
  │
probes (L,7,32)
  ├─ ProbeTokenEncoder (独立)
  │    -> probe tokens (L,32)
  │
  └─ cross-attention: probe 作 query, src tokens 作 key/value
       -> attn (B,L,128)
       -> ctx  (B,L,32)
       -> score head -> logits (B,L)
       -> softmax -> w (B,L)
```

翻译路径保持不变：

```
probes (L,7,32) -> MicroEncoder -> (L,32)
w (B,L) -> Σ_l w_l * e_l -> emb (B,32)
cond (B,40) + emb (B,32) -> trunk -> h (B,64)
h -> FiLM x3 -> rate_head / dur_head
```

### `RankerEncoder`

```
Conv1d(8, 32, k=7, pad=3)  + ReLU
Conv1d(32, 32, k=7, pad=6, dilation=2) + ReLU
Conv1d(32, 32, k=7, pad=12, dilation=4) + ReLU
-> transpose -> (B, 128, 32)
```

不加 FiLM，不吃 `cond`，不加残差（ranker 只需表征，不需要保持 identity）。

### `ProbeTokenEncoder`

```
Conv1d(7, 16, k=3, pad=1) + ReLU
Conv1d(16, 16, k=3, pad=1) + ReLU
mean over time -> (L, 16)
Linear(16, 32) -> (L, 32)
```

与 `MicroEncoder` 结构相同但是独立实例，不共享参数。

### Cross-attention

单头，显式实现，便于导出 attention map：

```
q = Linear(32,32)(probe_tokens)            # (L,32)
k = Linear(32,32)(src_tokens)              # (B,128,32)
v = Linear(32,32)(src_tokens)              # (B,128,32)
a = softmax(q @ k^T / sqrt(32), dim=-1)    # (B,L,128)
ctx = a @ v                                # (B,L,32)
```

`src_tokens` 和 `probe_tokens` 都在 `Ranker.forward` 内部计算，接口只暴露：

```python
weights, attn = ranker(x, probes)  # (B,L), (B,L,128)
```

### Score head

```
Linear(32,32) -> ReLU -> Linear(32,1)
```

最后一层 zero-init。初始权重精确为均匀分布，保证模型起点与 `uniform` 对照一致。代价是首步 `dL/dctx = 0`，编码器要到 score head 移动后才有梯度；因此敏感性与梯度测试在一步优化之后做。

### 时间长度与掩码

`x` 固定 128 bin，无 padding，因此 key 不需要 mask。probe bank 固定 32 bin。`mask` 只用于 loss，不进 attention。

## 数据层

训练只用 hybrid 240 对（180/24/36）和 big 26 对（17/3/6）。pure 532 对不参与训练，只用于生成探针 npz 与 probe audit。

`PairDataset` 改为一次提供翻译目标和 ranker 辅助目标：

```
x      (8, T)
cond   (40,)
gr     (6, T)
gd     (T,)
mask   (6, T)
target (L,)    composition_target(p.shares, library)，无 shares 时 uniform
probes (L,7,Tm)
```

删除：

- `sig` 字段
- `weights` 字段
- `sig_stats` 参数
- `RankerDataset`
- `LegacyPairDataset`
- `probe_weights()` 辅助函数（由 `target` 取代）
- `_pad_micros()`
- `micros` 字段

hybrid 的 `p.shares` 仍然可用，只作为 `target`。big pairs 没有 shares，`target` 为 uniform，训练时该 batch 不加辅助 loss。

## 训练循环

一个模式 = 一个全新模型 + 一个 optimizer，跑同一个循环。

```python
for epoch in range(epochs):
    lam_aux = aux_coef * max(0.0, 1.0 - epoch / aux_epochs)

    for batch in hybrid_loader:              # 完整一轮
        w = ranker(batch["x"], batch["probes"]) if mode == "ranker"
        loss = trans_loss(batch, w)
        if mode == "ranker" and lam_aux > 0:
            loss = loss + lam_aux * CE(w, batch["target"])
        step(loss)

    for batch in big_loader:                 # 完整一轮
        w = ranker(batch["x"], batch["probes"]) if mode == "ranker"
        loss = trans_loss(batch, w)
        step(loss)

    validate on hybrid val + big val
    early stop on big val loss
```

要点：

- 一个 `Adam`，参数 = `model.parameters() + ranker.parameters()`，`lr=3e-4`，`weight_decay=1e-2`。
- `trans_loss` 仍是 `demo_loss(..., lam=lam, weight=batch["mask"])`。
- 辅助 CE 只在 hybrid batch 上算，因为只有 hybrid 有 composition 标签。
- `aux_coef` 默认 0.1，`aux_epochs` 默认 30，之后线性降到 0。`aux_coef=0` 即纯 on-policy 消融。
- 早停看 big val loss，`patience=40`，`min_delta=1e-6`。
- 保存最优的 `(model, ranker)` 组合状态。
- 梯度裁剪 1.0，同时作用于两组参数。

### 模式定义

| 模式 | 探针条件 |
|---|---|
| `scratch` | 无探针 |
| `uniform` | 固定 `w = 1/L` |
| `ranker` | `w = ranker(x, probes)` |

三个模式各自从随机初始化开始，跑同一个循环，保证可比。`identity`、`affine` 仍直接计算，不训练。

## 配置

`RunCfg`（定义在 `training/train.py`）：

```python
model: str = "cnn-film"
slug: str = "end2end"
stamp: str | None = None
config_file: Path | None = None
run_root: Path = Path("experiments")
epochs: int = 150
batch_size: int = 8
lr: float = 3e-4
weight_decay: float = 1e-2
lam: float = 0.1
aux_coef: float = 0.1
aux_epochs: int = 30
patience: int = 40
seed: int = 42
T: int = 128
npz: Path = Path("data/demo/micro_npz")
processed: Path = Path("data/processed")
library: Path = Path("data/demo/probe_library.json")
raw_desktop: Path = (
    Path.home() / "CODE/perf_data/data/raw/magi_desktop/gcc16_native_base"
)
noise_benchmarks: tuple[str, ...] = ("505.mcf_r",)
modes: tuple[str, ...] = ("scratch", "uniform", "ranker")
```

删除字段：`epochs1`、`epochs2`、`epochs3`、`stage1_checkpoint`、`ranker_checkpoint`、`pure_ablation`。

新配置文件 `configs/cnn-film/end2end.toml`，删除 `configs/cnn-film/plan6d.toml` 和 `configs/cnn-film-demo/demo.toml`。

## 报告

`report.json` / `report.md` 结构：

```json
{
  "run_id": "...",
  "git": {...},
  "counts": {...},
  "train": {
    "epochs_run": 87,
    "best_epoch": 46,
    "hybrid_val_loss": 0.0,
    "big_val_loss": 0.0,
    "history": [{"epoch": 0, "hybrid_train": ..., "big_train": ..., ...}]
  },
  "heldout": {"identity": {...}, "affine": {...}, "scratch": {...}, "uniform": {...}, "ranker": {...}},
  "hybrid_test": {"ranker": {"log1p_rmse": ...}},
  "drop": {"ranker": {...}},
  "weights": {
    "entropy_mean": 0.0,
    "entropy_min": 0.0,
    "top1_counts": {"tt_chained": 3, ...},
    "per_benchmark": {"600.perlbench_r/ref": [0.1, 0.2, ...]}
  },
  "noise_floor": {...},
  "audit": {...}
}
```

指标列保持 `log1p_rmse`、`total_count_logratio`、`duration_log_rmse`、`runtime_logratio`、`shape_kl`。

权重诊断是本次改动的关键证据：如果 ranker 学到东西，熵应低于 `log(16)=2.77`，且不同 benchmark 的 top-1 probe 应有差异。

## 代码改动清单

新增：

- `tests/models/test_ranker.py`

重写：

- `src/perf_pred/models/ranker.py`：MLP 换成 CNN + cross-attention。
- `src/perf_pred/training/datasets.py`：删 `sig`/`weights`/`micros`，删 `RankerDataset`、`LegacyPairDataset`、`_pad_micros`、`probe_weights`。
- `src/perf_pred/training/train.py`：**唯一训练入口**。单循环 + baselines + drop test + 噪声底 + report。
- `scripts/run_plan6.sh` -> `scripts/run_end2end.sh`
- `tests/training/test_plan6.py` -> `tests/training/test_train.py`（改写为端到端测试）
- `tests/training/test_datasets.py`
- `tests/models/test_model_loss.py`、`tests/models/test_variants.py`（去掉 micros 路径）
- `tests/test_config.py`（`Plan6Cfg` -> `RunCfg`）
- `configs/README.md`

删除：

- `src/perf_pred/training/ranker_pipeline.py`（入口并入 `train.py`）
- `configs/cnn-film/plan6d.toml`
- `configs/cnn-film-demo/`
- `models/variants.py` 中的 `pure-uniform` 与 `pure` init

保留：

- `training/metrics.py`、`training/losses.py`、`models/baselines.py`、`models/cnn.py`、`config.py`
- `configs/cnn-film/end2end.toml`
- 噪声底（留在 `train.py`）

## 测试

新增 `tests/models/test_ranker.py`：

- `ranker(x, probes)` 返回 `(B,L)` 且每行和为 1。
- zero-init score head 时权重等于 `1/L`。
- 一次优化步之后，改变 `x` 会产生不同权重（非塌缩）。
- 一次优化步之后，梯度能到达 `src_enc` 和 `probe_enc`。
- attention 形状 `(B,L,T)`。

改写 `tests/training/test_train.py`：

- 用合成小数据跑 2 epoch，断言 report 有 `train`/`heldout`/`weights`/`drop`。
- 断言 hybrid 与 big 两个 loader 都被消费（记录 batch 计数）。
- 断言 `aux_coef=0` 时没有 CE 项。
- 断言 checkpoint 文件存在。

更新 `tests/training/test_datasets.py`：

- `target` 来自 shares；无 shares 时为 uniform。
- collate 后没有 `sig`/`weights`/`micros`。
- `probes` 仍只有一份。

## 已知风险

1. **权重塌缩。** 26 对 big 样本不足以推动 16 维权重。缓解：hybrid 每 epoch 参与、辅助 CE 退火、熵与 top-1 诊断。
2. **probe 路径被忽略。** 翻译 loss 可能发现 probe 条件无用。drop test 是判定标准；若 drop top 与 drop bottom 无差异，说明结构无效，需要换监督。
3. **删除 legacy 后无法复现 plan 2/3。** 旧 `experiments/` 报告保留，但代码不再能重跑。这是明确接受的代价。
4. **噪声底数值偏低。** `_noise_floor` 把一个 replicate 的全部 phase 合并成整段进度轴后再比较，bin 内速率被平均，得到约 0.0652。本轮保持原算法，只在报告限制里标注该偏差，不改写。

## 留给实现者的决定

- attention 是否加多头（默认单头）。
- 是否对零时长 bin 加 key mask（默认不加）。
- 辅助 CE 的退火曲线（默认线性）。
- 权重诊断写入 TensorBoard 的频率（默认每 epoch）。
- `RanKerEncoder` 是否加残差连接（默认不加）。
