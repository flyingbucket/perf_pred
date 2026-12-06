# Agent 任务：为 SPEC CPU2017 benchmark 仿写动态 microbenchmark 并采集

你在 /home/flyingbucket/CODE/perf_pred 仓库工作（branch feat/minimal-demo）。目标：为下列 8 个 benchmark 各写 2–3 个小 C benchmark（micro），模仿其热点/访存/分支模式，并在 magi_desktop 上采集 HPC 时序。产物供跨机预测模型作动态辅助信息。

benchmark 列表（只 ref size 相关源码）：
505.mcf_r, 519.lbm_r, 525.x264_r, 500.perlbench_r, 520.omnetpp_r, 531.deepsjeng_r, 544.nab_r, 548.exchange2_r

源码位置：/home/flyingbucket/CODE/perf_data/benchmark/cpu2017/benchspec/CPU/2017/<bench>/src/

## 每个 benchmark 的流程

1. 读源码，定位 2–3 个热点或特征模式（循环结构、访存 stride/随机/pointer-chase、分支可预测性、计算密度）。note 里给出文件与行号依据。不要套通用模板：micro 必须反映该程序的真实模式。
2. 每个模式写一个单文件 C micro 到 data/demo/micros/<bench>/<micro_id>/src.c：
   - 单线程、确定性、无文件 IO、无 malloc 抖动（启动时一次分配）。
   - 用外层循环次数把墙钟调到 10–40 秒（先估每迭代成本，再定循环数；可用 volatile _sink 防优化）。
   - 顶部注释写明模仿的热点与意图。
   - micro_id 形如 mcf_pointer_chase、lbm_stream_write。
3. 采集（harness 已实现，勿改）：
   uv run python -m perf_pred.demo.micros collect --src data/demo/micros/<bench>/<id>/src.c --id <id> --out data/demo/micros/<bench>/<id> --cores 0,1,2
   相邻 micro 可换 --cores 3,4,5 并行两个以省时；不要超过 6 核同时占用。
4. 检查 out/meta.json：status 必须 valid（时长 5–60s、无多路复用）。invalid 就调整循环数重采（重采前删除该 out 目录下的 parquet/csv/meta，保留 src.c）。
5. 写 out/note.md：热点依据（文件:行号）、micro 意图、实测时长。
6. 每个 benchmark 完成后写 data/demo/micros/<bench>/manifest.json：{"micros": ["<id>", ...]}。

## 结束条件

8 个 benchmark 全部有 manifest 且其中 micro 均 valid；最后写 data/demo/micros/manifest.json：{"benchmarks": {"<bench>": ["<id>", ...], ...}}，并返回一句话总结（每 bench 的 micro 数与时长范围）。

## 约束

- 不修改 src/perf_pred 下任何代码；不修改 data/processed、data/machines。
- 不跑 big benchmark 本体；只跑 micro。
- 采集失败（perf 权限等）立即停止并报告错误原文，不要伪造数据。
- 每个 benchmark 完成时 git commit 一次（message: feat(micros): <bench> dynamic microbenchmarks）。
