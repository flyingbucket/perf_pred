# Training 重构设计（2026-12-13）

## 1. 目的

`pairing` 和 `data` 已完成重构，`training` 仍停留在旧数据层：`machine_data.py`、`loop.py`、`train.py`、`data.py`、`metrics.py`、`evaluation.py` 以及四个 pipeline 都 import 已删除的 `data.corpus`、`data.dataset`、`data.progress`、`CANONICAL`。当前 `training` 实际不可运行。

本次把训练层重建在新的 `MachineData` 与可插拔 `pairing` 之上，同时明确职责边界：

- dataset 只提供原始数据：样本、源/目标机器 static、源/目标机器 probe library。
- 所有归一化、条件拼接、probe 编码属于模型算法，放 `models/`。
- 四个 pipeline 名字保留，协议按确认后的映射重写。
- 报告只产出 CSV。

## 2. 目标与非目标

### 目标

1. `PairDataset.__getitem__` 返回 `Sample(pair, src_static, dst_static, src_probe, dst_probe)`。
2. `src_static` / `dst_static` 是 `MachineData.static` 的原始 `(20,)`，不做 z-score。
3. `src_probe` / `dst_probe` 是整台机器的完整 probe library，形状 `(L, C, Tp)`，不归一化。
4. 数据从全局 `Mapping[str, MachineData]` 按 machine id 查询，dataset 不持有全量副本。
5. z-score 与 `[z(src), z(dst), z(dst)-z(src)]` 在模型 forward 内完成，代码在 `models/static.py`。
6. 四个 pipeline 共用一套 fit/eval runner；pipeline 只写数据划分与阶段编排。
7. `training` 非 pipeline 代码 ≤400 行；四个 pipeline 合计 ≤800 行（不含空行与注释仍按文件总行数计，目标留 10% 余量）。
8. `metrics.csv`、`history.csv` 取代 `report.md`、`report.json`、`probe_weights.json`。

### 非目标

- 不做 probe 显存共享或按机器去重；batch 内每条样本各自携带完整 probe library。
- 不改 `pairing` 的匹配语义与配置形状。
- 不追求旧报告字段一一对应；只保留可计算的指标。
- 不实现新的数据采集或 CSV 解码逻辑。

## 3. 约束

- `data` 不 import torch，不 import `training`。
- `pairing` 不 import torch，不 import `training`。
- `training` 不复制 `MachineData` 的 rates；`Pair` 已携带本样本 rates。
- 机器 id、bench、frequency、phase 均保留在 `Pair` 中，用于报告分组。
- 归一化统计量全 run 只拟合一次，固定后写入模型 buffer。
- 使用 `.venv/bin/python -m pytest`。

## 4. 方案

### A. 共享 runner + 四个薄 pipeline（采用）

`training/runner.py` 提供创建优化器、warmup、单个 stage 训练、全量评估、baseline 评分。四个 pipeline 只描述划分与阶段。

- 优点：一份训练循环，预算可控，bug 只修一处；与现有 `PipelineSpec` 注册表一致。
- 缺点：pipeline 文件需要读 runner 接口。

### B. 每个 pipeline 自带训练循环

- 优点：单文件可读。
- 缺点：fit/eval 重复四份，800 行预算很紧，行为容易漂移。淘汰。

### C. 声明式 protocol 配置

配置写 stage 序列，runner 解释执行。

- 优点：扩展新协议最省代码。
- 缺点：`mixed_pretrain` 的双臂对比、`cross_machine` 的机器留出很难声明化，抽象成本高于收益。淘汰。

## 5. 目标结构

```
src/perf_pred/training/
  run.py          RunData/load_run_data、RunContext、run 驱动、CSV 写出
  datasets.py     Sample / Batch / PairDataset / collate / loader
  runner.py       loss、per-pair metrics、optimizer、warmup、fit、evaluate、baselines
  train.py        CLI 入口：解析配置、覆盖参数、调用 run
  pipelines/
    __init__.py   PipelineSpec 注册表与 get_pipeline
    splits.py     bench 级划分工具
    staged_cv.py
    single_loop.py
    cross_machine.py
    mixed_pretrain.py

src/perf_pred/models/
  static.py       fit_static_stats / StaticNorm / static_normed
  transformer.py  接收原始 static 与 probe
  cnn.py          同上
  ranker.py       接收 (B, 2L, C, Tp)
  transformer_spec.py / cnn_spec.py / spec.py / registry.py / variants.py / baselines.py
```

## 6. 数据与样本

### 6.1 加载

`training/run.py`：

```python
@dataclass(frozen=True)
class RunData:
    machines: dict[str, MachineData]
    pairs: list[Pair]

def load_run_data(data_cfg: DataCfg, pairing_cfg: PairingCfg) -> RunData:
    machines = {m: load_machine(...) for m in data_cfg.machines}
    return RunData(machines, pair_all(machines, pairing_cfg))
```

- 只加载 `data_cfg.machines` 列出的机器；缺失机器由现有 `load_machine` 返回 `None` 或抛错，本层汇总后报错。
- `pair_all` 接收完整机器映射，方向与频率组合完全由 `[pairing]` 决定。
- 校验：同一 run 内每台机器的 probe name 集合必须一致。若不一致，在加载期报错并列出差异，避免 collate 时才失败。
- 校验：所有机器 `static.shape == (20,)`，由 `MachineData` 已保证。

### 6.2 样本

```python
@dataclass(frozen=True)
class Sample:
    pair: Pair
    src_static: Tensor   # (20,) float32
    dst_static: Tensor   # (20,) float32
    src_probe: Tensor    # (L, C, Tp) float32
    dst_probe: Tensor    # (L, C, Tp) float32
```

`PairDataset.__getitem__`：

1. `pair = self.pairs[i]`。
2. `src_md = self.machines[pair.src_machine]`、`dst_md = ...`。
3. `src_static = torch.as_tensor(src_md.static, dtype=torch.float32)`。
4. `src_probe = probe_tensor(src_md, self.channels, self.probe_T)`。
5. 不修改、不归一化任何数组。

`probe_tensor` 对每台机器懒缓存一份：每个 probe 取最高频率与最低相位，按名字排序。缓存是“每台机器一次”，不是“每个 pair 一次”；`Sample` 内仍各自持有该张量，collate 后为 `(B, L, C, Tp)`。

### 6.3 批

```python
@dataclass
class Batch:
    pairs: list[Pair]
    x: Tensor          # (B, C, T) log1p(src_rate)
    gr: Tensor         # (B, C, T) dst_rate
    src_static: Tensor # (B, 20)
    dst_static: Tensor # (B, 20)
    src_probe: Tensor  # (B, L, C, Tp)
    dst_probe: Tensor  # (B, L, C, Tp)
```

- `collate` 检查同批 `C`、`T`、`L`、`Tp` 一致，不一致时报出具体字段与形状。
- `Batch.to(device)` 返回新 Batch，`pairs` 原样保留。
- `loader(dataset, batch_size, shuffle, seed, num_workers)` 固定使用本 `collate`。

## 7. 模型侧归一化

`models/static.py`：

```python
STATIC_DIM = 20
STATIC_NORMED_DIM = 60

def fit_static_stats(machines: Mapping[str, MachineData]) -> tuple[Tensor, Tensor]:
    """(mean, std) over the run's machine static vectors; std floored at 1e-6."""

def static_normed(src_static: Tensor, dst_static: Tensor,
                  mean: Tensor, std: Tensor) -> Tensor:
    """(B, 60) = [z(src), z(dst), z(dst) - z(src)]."""

class StaticNorm(nn.Module):
    """Holds mean/std buffers and exposes forward(src_static, dst_static)."""
```

- `fit_static_stats` 在 `run.py` 中调用一次，覆盖 `data_cfg.machines` 中成功加载的全部机器。
- 统计量通过 `StaticNorm.load(mean, std)` 写入模型 buffer，随 checkpoint 保存。
- transformer 与 cnn 构造函数参数 `cond_dim` 改名 `static_dim`，默认 60。
- 模型 forward 接收 `Batch`，内部调用 `static_normed` 后再进入 `cond_proj` / FiLM。
- 不使用 `cond` 这个名称；代码中只保留 `static_normed`、`static_dim`。

## 8. 模型接口

`ModelSpec` 精简为训练真正需要的钩子：

```python
@dataclass(frozen=True)
class ModelSpec:
    name: str
    default_pipeline: str
    allowed_pipelines: frozenset[str]
    variants: Mapping[str, Variant]
    baselines: tuple[str, ...]
    trained_variants: tuple[str, ...]
    build: Callable[[RunCfg, Variant], nn.Module]
    build_aux: Callable[[RunCfg, Variant, int], nn.Module | None]
    forward: Callable[[nn.Module, nn.Module | None, Batch, str], Prediction]
    aux_loss: Callable[[nn.Module | None, Batch, Tensor | None, str], Tensor | None]
    no_decay: Callable[[nn.Module, nn.Module | None], list[Tensor]]
```

删除 `drop_test`、`weight_report`、`checkpoint`、`load`、`parameters` 钩子。checkpoint 由 `torch.save({"model": ..., "aux": ...})` 统一处理。

一次 run 比较多个 variant。`[params] modes` 列出本次要训练的 variant 名，缺省用 `ModelSpec.trained_variants`；每个名字必须在 `spec.variants` 中且 `variant.trainable` 为真。runner 对每个 mode 独立建模型、训练、评估、写 CSV 与 checkpoint，`mode` 列记录当前 variant。baseline 不进 `modes`，由 pipeline 单独评分。

`Prediction = (pred_log1p_rates (B,C,T), signal | None)`。

### probe 使用

- `src_probe` 与 `dst_probe` 按行拼接成 `(B, 2L, C, Tp)`。
- transformer 的 cross-attention 对 2L 个 probe token 做注意力；`off` 模式不传入。
- `uniform` 模式对 2L 行做固定平均。
- cnn 的 ranker 输出 `(B, 2L)` 权重；辅助 loss 目标为均匀分布 `1/(2L)`，在 `cnn_spec.aux_loss` 内生成，不需要 dataset 提供 `target`。

## 9. Pipeline 协议

四个 pipeline 都从 `RunData.pairs` 出发，按 `pair.src_machine`、`pair.dst_machine`、`pair.bench_name` 分组。

### staged_cv

- 配置：`folds`、`epochs`、`lr`（可选，缺省用 `[params].lr`）。
- 按 benchmark 名称做 k-fold，benchmark 不跨折。
- 每折：其余 bench 训练，留出 bench 测试；训练 `epochs` 轮。
- 指标按 fold、benchmark 写入 `metrics.csv`。

### single_loop

- 配置：`epochs`、`patience`、`val_frac`、`test_frac`。
- benchmark 级 train/val/test 划分。
- 每 epoch 训练后在 val 上算损失；连续 `patience` 轮无改善则停止。
- 最终在 test 上评分。

### cross_machine

- 配置：`holdout_machine`、`epochs`、`finetune_epochs`。
- 训练集：`dst_machine != holdout_machine` 的全部 pair。
- 测试集：`dst_machine == holdout_machine` 的全部 pair。
- 先在训练集训练 `epochs`，再在训练集中 `src_machine` 属于 holdout 的 pair 上微调 `finetune_epochs`（若不存在则跳过微调并写 warning）。

### mixed_pretrain

- 配置：`target_src`、`target_dst`、`folds`、`pretrain_epochs`、`finetune_epochs`。
- 目标 pair：`src_machine == target_src and dst_machine == target_dst`。
- 按 benchmark 对目标 pair 做 k-fold；每折留出的 benchmark 同时从预训练集与微调集排除。
- 预训练集：非目标 pair 中 `bench_name` 不在本折留出集合的全部 pair。
- 两臂，逐折执行：
  - `pretrain`：在预训练集训练 `pretrain_epochs`，再在本折目标 pair 训练集微调 `finetune_epochs`。
  - `no_pretrain`：从零在本折目标 pair 训练集训练 `finetune_epochs`。
- 两臂使用相同 seed、相同折划分；指标只在本折留出 benchmark 上计算，写同一 `metrics.csv`，由 `arm` 与 `fold` 列区分。

### 模型与 pipeline 的允许关系

保持现状：

| model | allowed pipelines |
| --- | --- |
| `transformer` | `staged_cv`、`cross_machine`、`mixed_pretrain` |
| `cnn-film` | `staged_cv`、`single_loop` |

`allowed_pipelines` 在配置加载期校验；不满足时报出模型、pipeline 与允许集合。

## 10. 配置

顶层保留 `pipeline` 字段，新增 `[pipelines.<name>]` 表。只有当前选中的 pipeline 可以出现，键由该 pipeline 自己的 dataclass 校验。

```toml
model = "transformer"
pipeline = "staged_cv"
slug = "end2end"

[params]
device = "cuda"
epochs = 150
batch_size = 8
lr = 3e-4
weight_decay = 1e-2

[pipelines.staged_cv]
folds = 4
epochs = 150
```

规则：

- `[pipelines]` 只能包含一个子表，名字必须等于顶层 `pipeline`。
- `PipelineSpec` 增加 `parse: Callable[[dict], Any]`；`config.loader` 在验证阶段调用，未知键立即报错。
- `[params]` 继续承载模型与优化器参数，由 `RunCfg` 校验；`modes` 列出本次要跑的 variant。
- `staged_cv` 增加 `folds`、`epochs`；`single_loop` 增加 `epochs`、`patience`、`val_frac`、`test_frac`；`cross_machine` 增加 `holdout_machine`、`epochs`、`finetune_epochs`；`mixed_pretrain` 增加 `target_src`、`target_dst`、`folds`、`pretrain_epochs`、`finetune_epochs`。
- `cond_dim`、`probe_machine`、`npz`、`processed`、`library`、`pc_*`、`magi_*`、`stage_hybrid_frac` 等旧字段删除。

## 11. 报告

run 目录下只写：

- `metrics.csv`：每个 pair 的每个指标一行，`src_machine`、`dst_machine`、`src_freq`、`dst_freq` 均填实。

  指标：`log1p_rmse`、`log1p_rmse_per_ch`、`total_rate_logratio`、`shape_kl`。

  ```
  pipeline,arm,mode,fold,split,benchmark,src_machine,dst_machine,
  src_freq,dst_freq,metric,value
  ```

- `history.csv`：每行一个 epoch 记录。

  ```
  pipeline,arm,mode,fold,stage,epoch,train_loss,val_loss
  ```

- `config.json`、`run.json`：沿用现有 config 包的快照与 provenance，不属于 metric 汇报。

删除所有 `report.md`、`report.json`、`probe_weights.json`、`*_weights.json` 写出代码。probe 权重如需保留，写 `probe_weights.csv`，列：

```
pipeline,arm,mode,fold,benchmark,src_machine,dst_machine,probe,weight
```

## 12. 预算

| 文件 | 目标行数 |
| --- | ---: |
| `training/run.py` | 130 |
| `training/datasets.py` | 110 |
| `training/runner.py` | 180 |
| `training/train.py` | 45 |
| **非 pipeline 合计** | **≤550** |
| `pipelines/__init__.py` | 70 |
| `pipelines/splits.py` | 45 |
| `pipelines/staged_cv.py` | 170 |
| `pipelines/single_loop.py` | 120 |
| `pipelines/cross_machine.py` | 110 |
| `pipelines/mixed_pretrain.py` | 170 |
| **pipeline 合计** | **≤800** |

行数按 cloc 的 Python code 统计（空行与注释不计）。

超预算时先删重复的报告字段与兼容分支，不压缩可读性。

## 13. 错误处理

- 空训练集：报出 pipeline 名称与筛选条件后退出。
- `staged_cv` 的 `folds` 大于 benchmark 数：报出两者数值。
- `cross_machine` 的 `holdout_machine` 不在 `data.machines`：配置加载期报错。
- `mixed_pretrain` 的目标 pair 不存在：报出 `(target_src, target_dst)`。
- batch 形状不一致：报出字段、期望形状、实际形状。
- probe name 集合不一致：加载期列出缺失与多余名称。

## 14. 测试

- `tests/training/test_datasets.py`：Sample 字段、原始 static/probe、懒缓存、collate 形状、错误信息。
- `tests/training/test_runner.py`：一个 stage 能降低 tiny 模型 loss；warmup；evaluate 返回 per-benchmark 行。
- `tests/training/test_pipelines.py`：四个协议在合成 `MachineData` 上的划分与 CSV 行；`mixed_pretrain` 的留出 bench 不进入预训练与微调。
- `tests/training/test_metrics.py`：`log1p_rmse_per_ch` 与整体 `log1p_rmse` 的关系，四指标键存在。
- `tests/models/test_static.py`：`fit_static_stats` 的 mean/std、`static_normed` 的 `(B,60)` 与差分项。
- 旧 `tests/training` 中依赖 `data.corpus` 的用例删除。

## 15. 交给实现者的决定

- probe 懒缓存的实现方式（模块级 `lru_cache` 或 dataset 字典）。
- CSV 写入放在 `run.py` 还是 runner；要求只有一处写文件。
- checkpoint 的文件名与目录保持 `checkpoints/<pipeline>_<mode>_<fold>.pt`。
- `eval` 是否复用 `head` 零初始化重置逻辑；不影响外部行为。
