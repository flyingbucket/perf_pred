# 统一模型分支设计

日期：2026-12-09
状态：待批准

## 意图

现在模型按分支隔离：`models/transformer` 和 `models/cnn-film` 各自演进，共享的 `perf_pred/data` 却在 transformer 分支上经历了重构（固定 `T` 改为按 size 的 `bins`），cnn 分支无法直接使用。分支隔离让共享代码的每次改动都要重复移植，也让“跑哪个模型”变成切分支，而不是配置。

目标是：**一个 `main` 承载所有模型，用配置文件的 `model` 和 `pipeline` 选择模型结构与训练流程；需要大重构或新增模型时再开分支，完成后合回 `main`。**

## 目标

- 把 `models/transformer` 的最新提交合入 `main`（fast-forward）。
- 在 transformer 的 data 模块上恢复 cnn-film 的 `ProgressCNN` 和 `Ranker`，去掉与固定 `T=128` 的耦合。
- `train.py` 保持唯一训练入口，负责配置解析、模型路由、训练流程路由、运行目录与报告落盘。
- 模型结构做成注册表插件：`MODELS[model]`。
- 训练流程做成注册表插件：`PIPELINES[pipeline]`。
- 现有 transformer 的 staged k-fold CV 与 cnn 的单循环 + early stop 都保留，行为不变。
- 新增模型或训练流程时只增加注册项，不改 `train.py` 主流程。

## 非目标

- 不重新设计 transformer 的分 stage / k-fold 算法。
- 不把 cnn 的训练算法改成 transformer 的 staged CV。
- 不纳入 cnn-film stash `fdf1d06`（`src_cond` / per-probe FiLM / pooled ranker）；本次基线是 `beff3ad` 已提交版。
- 不重新采集数据，不跑完整训练。
- 不改 `demo_loss`、`data/` 的 numpy/polars 产物格式。
- 不改 `experiments/` 的目录布局。

## 反目标

- 两个模型仍然需要切分支才能跑。
- `train.py` 里出现新的 `if model == ...` 长链；路由必须走注册表。
- cnn 的 `T` 仍然写死在模块里，配置改 `bins` 后模型不动。
- 为了接入插件而改变任一模型已验证的训练行为或报告指标。
- 合并后 `main` 无法用一条命令跑通 transformer 的现有配置。

## 约束

- `main` 目前只有 `init` 提交；`models/transformer` 是它的后代，因此合入是 fast-forward。
- `models/transformer` 已包含 `models/cnn-film` 的 tip `beff3ad` 作为祖先；cnn 代码从 `beff3ad` 取回，而不是重新实现。
- `models/transformer` 在 `4fa4eae` 主动删除了 `models/cnn.py`、`models/ranker.py` 和 cnn 的 `variants`。
- `training/{datasets,losses,metrics}.py` 两分支一致，不需要移植。
- 新 data 模块按 `cfg.bins` 生成宽度；`training/datasets.py::collate` 用 `torch.stack`，同一 batch 必须等宽。现有 transformer 配置把所有 big size 设为 1024 才满足这个前提。
- `ProgressCNN.__init__` 的 `T` 参数当前未被使用；CNN 卷积对时间长度天然无关。
- 只有一对机器（`magi_tp -> magi_desktop`）。

## 现状

```
main (init)
 └─ feat/minimal-demo
      ├─ models/cnn-film (beff3ad)   CNN + Ranker + 单循环训练
      └─ models/transformer (c969cc5)
            staged CV、bins 重构、删除 CNN/Ranker
```

`models/transformer` 的 `train.py` 已是唯一训练入口，但 `RunCfg` 和 `run()` 是 transformer 专用的；cnn 的 `train.py` 是另一份。`_load_data` 只接受单一 `T` 时代的 manifest，cnn 需要改用 `bins`。

## 方案

考虑过三条：

**A. 两个注册表 + 轻 Protocol（已选）。** `MODELS` 和 `PIPELINES` 各一个字典，值为带 `build` / `forward` / `run` 的 dataclass。`train.py` 只做解析、建上下文、查表、调用、落盘。模型与流程各自独立，后续加项只加注册。代价是两条 pipeline 的代码仍分两份（现在也分两份），但边界清晰、可单测。

**B. 动态导入插件。** 按名字 `importlib` 加载，无中心表。更像插件，但拼错名字只能运行时失败，测试难枚举。可作为 A 之上的可选扩展，不作为第一版。

**C. 单一泛化 stage-list 训练器。** 把 cnn 也表达成 stage 列表 + 回调。统一度最高，但会改动两个模型已验证的训练行为。风险大，不选。

选 A：满足“配置自动加载”，同时不重写两条已验证的训练流程。

## 分支流程

1. `git checkout main`
2. `git merge --ff-only origin/models/transformer`
3. 从 `main` 建 `feat/unified-models`
4. 分提交完成：恢复 cnn/ranker → 模型注册表 → pipeline 注册表（先抽 transformer）→ 抽 cnn pipeline → 重写 `train.py` 路由 → 更新 `infer_big` / 配置 / 文档
5. `uv run pytest` 全绿
6. 向 `main` 提 PR

不合 `feat/minimal-demo`，不纳入 stash。

## 配置

保留现有 `[params]` 扁平结构和“未知键报错”。新增顶层保留键 `pipeline`：

```toml
model = "transformer"      # 模型目录 + 模型注册表键
pipeline = "staged_cv"     # 训练流程注册表键
slug = "end2end"
description = "..."

[params]
stage_epochs = [30, 60, 90, 150]
stage_hybrid_frac = [1.0, 0.6, 0.3, 0.0]
folds = 4
tokens = 256
patch = 4

[params.bins]
hybrid = 1024
train = 1024
ref = 1024
test = 1024
probe = 64
```

规则：

- `pipeline` 缺省时取 `MODELS[model].default_pipeline`；transformer 为 `staged_cv`，cnn-film 为 `single_loop`。
- `pipeline` 不在 `PIPELINES` 中时，在加载配置阶段报错，并列出可用名字。
- `model` 不在 `MODELS` 中时同样在加载阶段报错。
- 组合必须在该模型的 `allowed_pipelines` 中。不兼容组合在加载阶段报错，并列出该模型允许的 pipeline。第一版只声明：`transformer -> {staged_cv}`，`cnn-film -> {single_loop}`。
- `RunCfg` 第一版保留为所有模型和流程的字段并集；未知键仍然拒绝。理由：只有两个模型、两条流程，并集最小且不破坏现有 `[params]` 配置和测试。若后续插件增多，再拆成 `[model.params]` / `[pipeline.params]` 两段。

cnn-film 配置示例：

```toml
model = "cnn-film"
pipeline = "single_loop"
slug = "end2end"

[params]
epochs = 150
batch_size = 8
lr = 3e-4
aux_coef = 0.1
aux_epochs = 30
patience = 40

[params.bins]
hybrid = 128
train = 128
ref = 128
test = 128
probe = 32
```

## 模型插件

新增 `src/perf_pred/models/registry.py`：

```python
Prediction = tuple[Tensor, Tensor, Tensor | None]  # rates, durations, signal


@dataclass(frozen=True)
class ModelSpec:
    name: str
    default_pipeline: str
    allowed_pipelines: frozenset[str]
    variants: Mapping[str, Variant]
    build: Callable[[RunCfg, Variant], nn.Module]
    build_aux: Callable[[RunCfg, Variant, int], nn.Module | None]
    forward: Callable[..., Prediction]  # (model, aux, batch, mode, probe_mask=None)
    aux_loss: Callable[
        [nn.Module | None, dict[str, Tensor], Tensor | None, str], Tensor | None
    ]
    no_decay: Callable[[nn.Module, nn.Module | None], list[Tensor]]
    parameters: Callable[[nn.Module, nn.Module | None], list[Tensor]]
    drop_test: Callable[..., dict]  # model-specific probe ablation report
    checkpoint: Callable[[nn.Module, nn.Module | None], dict]
    load: Callable[[RunCfg, Variant, int, dict], tuple[nn.Module, nn.Module | None]]


MODELS: dict[str, ModelSpec] = {
    "transformer": TransformerSpec,
    "cnn-film": CnnFilmSpec,
}
```

要点：

- `forward` 吸收 probe bank 扩展、`mode` 解释和 `reconstruct`，pipeline 只拿绝对预测。
- `signal` 是 transformer 的 attention `(B,L,T)` 或 cnn 的 `(B,L)` 权重，用于 entropy / drop test / weight report；不适用时为 `None`。
- `build_aux` 只给 cnn 的 `Ranker`；transformer 返回 `None`。
- `variants` 每个模型各自持有，不再共用一份含 `attn` 和 `ranker` 冲突名字典。`models/variants.py` 只保留 `Variant` dataclass 和共用的 `BASELINES` 判定。
- `build` / `build_aux` / `load` 都接收 `Variant`；cnn 只在 `variant.probes == "ranker"` 时构造 `Ranker`，`scratch`/`uniform` 的 checkpoint 里 `aux` 为 `None`。`n_probes` 由调用方从 probe bank 行数传入，不从 state dict 猜。
- `forward` 增加可选 `probe_mask`：transformer 的 drop test 用它屏蔽 probe 后再 softmax，cnn 忽略。两种 drop test 的机制不同，因此 `drop_test` 作为 `ModelSpec` 钩子，而不是强行共用一个实现。
- `checkpoint` 统一写入 `{"model": ..., "aux": ...}`；旧 cnn checkpoint 键名 `{"model","ranker"}` 由 cnn 的 `load` 兼容读取。
- `RunCfg.modes` 默认改为 `None`，模型选定后解析为该 spec 的 `TRAINED_VARIANTS`，避免 cnn run 误跑 `attn`。

## 训练流程插件

新增 `src/perf_pred/training/pipelines/__init__.py`：

```python
@dataclass
class RunContext:
    cfg: RunCfg
    spec: ModelSpec
    data: dict
    run_dir: Path
    writer: SummaryWriter


@dataclass(frozen=True)
class PipelineSpec:
    name: str
    run: Callable[[RunContext], PipelineResult]
    markdown: Callable[[dict], str]


@dataclass
class PipelineResult:
    report: dict
    history: dict
    metrics: dict


PIPELINES: dict[str, PipelineSpec] = {
    "staged_cv": staged_cv,
    "single_loop": single_loop,
}
```

- `staged_cv`：把现有 transformer `run()` 的 stage0 + k-fold + 报告组装原样搬入，模型构造改为 `ctx.spec.build(cfg)`，前向改为 `ctx.spec.forward(...)`。
- `single_loop`：把现有 cnn `run()` 的 b_train/b_val/b_test 划分、early stop、ranker 辅助 loss、drop test、权重报告搬入，模型构造/前向走 spec。
- 共享的 `_mode_metrics`、`_weight_report`、`_drop_test`、`_noise_floor` 移到 `pipelines/common.py`；只在某个 pipeline 用到的保持在该 pipeline 内。
- 每个 pipeline 自己决定 report 的键；`train.py` 只负责写 `report.json` / `report.md`。

## train.py 职责

重写后只保留：

1. `argparse`：`--config`、`--model`、`--pipeline`、`--slug`、`--stamp`、`--run-root`、`--epochs`、`--seed`、`--modes`。
2. 加载 TOML，构造 `RunCfg`，解析 `model` / `pipeline`。
3. 查 `MODELS` 和 `PIPELINES`，未知即报错。
4. 建 `run_dir`、写 `config.json` / `run.json`、开 `SummaryWriter`。
5. 调用共享 `load_data(cfg)`。
6. 调 `pipeline.run(RunContext(...))`。
7. 写 `report.json` / `report.md`，关闭 writer，打印指标与报告路径。

`_load_data` 从 transformer 版迁到 `training/data.py` 并只在 `bins` 上工作；`_splits`、`_cv_folds`、`_split_big` 归各自 pipeline。

## cnn 适配 bins

- 从 `beff3ad` 取回 `models/cnn.py`、`models/ranker.py` 及其测试。
- `ProgressCNN` 删除未使用的 `T` 构造参数；卷积本身与长度无关，不在网络里锁宽度。
- 预测宽度全部来自 `cfg.bins`：`hybrid` 用于 hybrid 对，`train/ref/test` 用于 big 对，`probe` 用于 probe bank。
- `_load_data` 改为 `bins=cfg.bins`，不再传单一 `T`。
- `collate` 增加显式宽度检查：同一 batch 的 `T` 不一致时抛出可读错误，提示把同一 pipeline 内的 size bins 设为相等，而不是抛出 `torch.stack` 的原始错误。
- cnn 配置默认 `train/ref/test = 128`，与 `beff3ad` 的训练行为一致；改配置即可换宽度。

**数据选择按 pipeline 保留，不改 data 模块。** `beff3ad` 的 cnn 用 `sizes=("ref","test")` 和固定 200 行门限，得到 26 对；transformer 用 `sizes=("ref","train","test")` 和 `ceil(min_rows_per_bin * bins[size])` 门限，得到 49 对。为守住“训练行为不变”，`load_data` 接受 `sizes` 和门限参数：`single_loop` 传 `("ref","test")` 与旧门限，`staged_cv` 传 `("ref","train","test")` 与 bins 门限。data 模块本身不改。

## infer_big.py 适配

`scripts/infer_big.py` 现在直接导入 transformer 的 `_load_data`、`_splits`、`_mode_metrics`、`ProgressTransformer`。改为：

- 从 `perf_pred.models.registry` 取 `MODELS[cfg.model]` 建模型和加载 checkpoint。
- 从 `perf_pred.training.data` 取 `load_data`。
- `--pipeline` 或从 `config.json` 读 `pipeline`，决定走 `staged_cv` 的 fold 推理还是 `single_loop` 的单一 checkpoint 推理。
- 第一版至少保证 transformer 的 `fold` / `stage0` 策略行为不变；cnn 推理可只支持单一 checkpoint。

## 测试

- `tests/models/test_registry.py`：两个 spec 可 `build`、`forward` 在 `T ∈ {32,128,256}` 下形状正确、checkpoint 往返。
- `tests/models/test_variants.py`：改为分别校验 transformer 和 cnn 的 variant 表。
- `tests/models/test_cnn.py`：从 `beff3ad` 取回并按新接口调整。
- `tests/training/test_pipelines.py`：`PIPELINES` 含 `staged_cv` / `single_loop`；未知名字报错；两条 pipeline 在合成小数据上各跑一轮并写 report。
- `tests/training/test_train.py`：`run(cfg)` 按 `cfg.pipeline` 分发；保留现有 staged CV 的断言。
- `tests/training/test_datasets.py`：增加 batch 宽度不一致的可读报错测试。
- `tests/test_config.py`：`pipeline` 解析、缺省、未知值报错；不兼容的 `model` × `pipeline` 组合报错并列出合法配对。
- `tests/scripts/test_infer_big.py`：更新导入后保持现有断言。

## 实施顺序

1. fast-forward `main`，建工作分支。
2. 恢复 cnn/ranker/测试，改 `bins` 适配，先让 cnn 单测过。
3. 抽 `training/data.py::load_data`，transformer 仍走旧路径，测试过。
4. 建 `models/registry.py`，两个模型接入，测试过。
5. 建 `pipelines/`，先抽 `staged_cv`，transformer 端到端小样本过。
6. 抽 `single_loop`，cnn 端到端小样本过。
7. 重写 `train.py` 为纯路由器。
8. 更新 `infer_big.py`、`configs/`、`configs/README.md`。
9. 全量 `uv run pytest`，提交 PR。

## 回滚

- 合并前 `main` 指向 `2c6e74f`；`git reset --hard 2c6e74f` 可回到空骨架。
- 统一工作全部在 `feat/unified-models`，未合入前 `main` 不受影响。
- cnn 代码来自历史提交，不删除 `models/cnn-film` 和 `models/transformer` 分支，便于对照。

## 已定的实现取舍

builder check 提出的四处，三处按以下判断定下：

1. **cnn 数据选择保持 `beff3ad` 行为**：`single_loop` 用 `sizes=("ref","test")` 与旧 200 行门限；`staged_cv` 用 transformer 现有选择。见“cnn 适配 bins”一节。
2. **probe ablation 走 `ModelSpec.drop_test` 钩子**：transformer 用 `probe_mask`，cnn 用权重置零后归一，两者机制不同，不强行统一；`forward` 只增加可选 `probe_mask` 参数。
3. **模型钩子接收 `Variant` 与 `n_probes`**：`build` / `build_aux` / `load` 都拿到 `Variant`；`n_probes` 由数据侧传入。`RunCfg.modes` 默认 `None`，模型选定后取该 spec 的 `TRAINED_VARIANTS`。
4. **只允许已声明的 `model` × `pipeline` 配对**：每个 `ModelSpec` 带 `allowed_pipelines`，加载配置时校验；不兼容组合报错并列出合法配对。第一版 `transformer -> {staged_cv}`、`cnn-film -> {single_loop}`。

## 留给构建者的决定

- `PipelineSpec.markdown` 的签名是否足够覆盖两条流程；若不够，改为 `PipelineSpec.format_report(report) -> tuple[dict, str]`。
- `_weight_report` / `_drop_test` 的具体归属（common 还是单 pipeline），以最小共享为准。
- cnn checkpoint 兼容读取是否需要保留旧键名，还是只支持新格式并加迁移说明。
