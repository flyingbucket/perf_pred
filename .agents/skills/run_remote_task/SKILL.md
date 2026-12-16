---
name: run-remote-task
description: 在 perf_pred 项目中推送任务脚本，通过 SSH 在 embed97 或 embed97_jump 上运行测试、训练、评估或原始数据分析，再用 rsync 回收并分析日志和本次产物。用户要求在课题组服务器上运行并查看结果时使用。
---

# 在课题组服务器上运行任务

本地仓库为 `/home/flyingbucket/CODE/perf_pred`，远程仓库默认是远程账号下的 `~/CODE/perf_pred`，首次使用时用只读 SSH 命令确认。优先使用 `embed97`，直连不可用时使用 `embed97_jump`。一旦选定，本次提交、状态检查和 `rsync` 使用同一个 SSH 别名。远端 `$HOME` 由远端 shell 解析。

## 准备并推送

1. 查看本地工作区、当前分支和 Git upstream。根据任务确认命令、配置、数据路径和远端运行环境，优先沿用项目已有入口。收集本次运行需要的代码和配置，暂存并提交明确属于本次任务的文件，保留其他工作区改动。推送到对应远程分支后记录 remote、branch 和完整 commit SHA。若关键输入尚未提交或推送失败，先解决再运行。
2. 每个任务创建 `scripts/pseudo_cicd/<run_id>.sh`。`run_id` 用 UTC 时间戳加简短关键词，例如 `20261215T174210Z-resnet-smoke`。同一秒发生冲突时加短后缀。脚本用 Bash，开头用注释简述任务、输入和预期产物。将脚本和本次需要的改动一同提交、推送。任务参数通过参数列表传入，路径和参数正确引用。
3. 脚本开头检查当前目录是远程主仓库根目录，且 `HEAD` 精确等于本次推送的 SHA。检查所需环境、输入和输出目录。用非交互方式加载该仓库手动运行时使用的 Python 环境，例如调用根目录的 `.venv/bin/python`。

## 在远程执行并记录

1. 代码、配置和任务脚本统一通过本地 `git push` 和远程 `git pull --ff-only <remote> <branch>` 同步。通过 SSH 进入 `~/CODE/perf_pred`，检查是否有已跟踪的未提交改动、分支分叉或仍在使用该 checkout 的任务。确认可更新后切换到已推送的目标分支，再拉取并核对 `HEAD` 等于本次推送的 SHA。将这些操作写入 SSH 启动命令，让拉取先于执行新脚本。遇到远端改动、任务冲突、拉取失败或 SHA 不符时停止并报告，避免强制重置。代码同步只走 Git，禁止用 tar、rsync、SCP 或临时 worktree 上送源码和未提交改动。
2. 在远程主仓库根目录执行 `bash scripts/pseudo_cicd/<run_id>.sh`，传入预期 SHA。调度器或可重连会话也应显式从该根目录启动。使用根目录的代码、Python 环境和现有 `data/cache/`，沿用手动运行的数据与缓存配置。同一 checkout 上的任务需要不同版本时，等前一个任务退出后再切换分支或拉取。
3. 将脚本自身和各主要命令的 stdout、stderr 保存到远程主仓库的 `artifact_cicd/<run_id>/`，例如 `script.log`、`test.log` 或 `train.log`。默认用 `>文件 2>&1`，需要分别分析时分别保存。如果用 `tee`，保留任务命令的真实退出码。把 SSH 启动和 Git 拉取阶段的输出保存到本地对应目录的 `ssh.log`，便于诊断脚本启动前的错误。
4. 记录实际提交 SHA、命令、开始和结束时间、退出码及产物路径。可用 `EXIT` trap 在正常退出与任务报错时写入完成状态并保留原退出码。长任务沿用服务器已有的调度方式或可重连会话，记录作业 ID 或会话名，等待任务结束。SSH 中断或返回不明确时，先查作业或状态文件，确认未启动后再重试。
5. 实验使用与手动运行相同的启动入口和输出配置。项目默认生成 `experiments/<model>/<stamp>-<slug>/`，沿用模型分类及远端现有的实验存储链接。记录本次实际生成的目录。禁止为远程任务统一设置 `experiments/pseudo_cicd/` 或将实验原生产物写入 `artifact_cicd/`。

## 回收并分析

1. 任务结束后，即使退出码非零，也用 `rsync` 回收远端 `artifact_cicd/<run_id>/` 到本地对应目录，例如 `rsync -a -e ssh "$host:$remote_root/artifact_cicd/$run_id/" "$local_root/artifact_cicd/$run_id/"`。`remote_root` 用已确认的远端绝对路径。`artifact_cicd/` 由根目录 `.gitignore` 排除，无需将产物提交到 Git。
2. 实验任务另用 `rsync` 回收 `experiments/` 中本次实际生成的日志、指标和结果报告，保留其相对路径。数据集和大型 checkpoint 按任务需要单独取回。同步后阅读本地文件，按任务分析测试通过情况、异常、指标和输出数据。分别记录远端执行失败、回收失败和缺失文件。
3. 汇报运行 ID、主机别名、提交 SHA、实际执行的命令、退出状态、本地日志和结果路径，以及基于结果的结论。完成状态以远端任务结果和已读取的产物为准。
