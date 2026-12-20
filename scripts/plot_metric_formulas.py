"""Render the rate metrics in evaluation/metrics.py with Matplotlib MathText."""

import argparse
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "assets" / "metric_formulas.png"


def draw_metrics():
    width, height = 12, 16.55
    fig = Figure(figsize=(width, height), facecolor="white")
    ink, muted, teal = "#182e3a", "#48616c", "#00695e"
    left, right = 0.48, width - 0.48

    def label(x, y, content, size=13, color=ink, **style):
        fig.text(
            x / width,
            1 - y / height,
            content,
            va="center",
            fontsize=size,
            color=color,
            **style,
        )

    def rule(y):
        fig.add_artist(
            Line2D(
                [left / width, right / width],
                [1 - y / height] * 2,
                transform=fig.transFigure,
                color="#c5d4d4",
                lw=0.8,
            )
        )

    label(left, 0.52, "时序速率预测的评估指标", 30, weight="bold")
    label(
        left,
        1.13,
        r"输入 $X\,[C,T]$，$C$ 为通道数，$T=1024$ 为时序长度。micro benchmark 提供辅助测量信息。",
    )
    label(
        left,
        1.57,
        r"评估比较目标真实速率 $Y$ 与预测速率 $\hat{Y}$，两者形状均为 $[C,T]$。"
        r"若模型输出 log1p 值 $Z$，则 $\hat{Y}_{ct}=e^{\max(0,Z_{ct})}-1$。",
    )
    label(
        left,
        2.04,
        r"$S_c=\sum_t Y_{ct},\quad \hat{S}_c=\sum_t\hat{Y}_{ct},\qquad"
        r" e_{ct}=\ln(1+\hat{Y}_{ct})-\ln(1+Y_{ct})$",
        16,
    )

    label(left, 2.82, "单样本评分", 22, teal, weight="bold")
    label(
        left,
        3.25,
        "下式各给出一个样本的得分。报告均值为该指标在所有得分有限的样本上的算术平均。",
        color=muted,
    )
    pair_metrics = [
        (
            "log1p_rmse",
            "所有通道和时间点一起计算 RMSE",
            r"\sqrt{\frac{1}{CT}\sum_{c,t} e_{ct}^2}",
        ),
        (
            "log1p_rmse_per_ch",
            "每个通道先开方，再对通道取平均",
            r"\frac{1}{C}\sum_c\sqrt{\frac{1}{T}\sum_t e_{ct}^2}",
        ),
        (
            "total_rate_logratio",
            "逐通道比较沿时间轴累加的速率",
            r"\frac{1}{C}\sum_c\left|\ln\frac{1+\hat{S}_c}{1+S_c}\right|",
        ),
        (
            "shape_kl",
            "真实时间分布到预测时间分布的 KL 散度",
            r"\frac{1}{C}\sum_{c,t}p_{ct}\ln\frac{p_{ct}}{q_{ct}}",
        ),
    ]
    formula_x = 5.6
    for i, (name, meaning, formula) in enumerate(pair_metrics):
        y = 3.58 + 0.82 * i
        rule(y)
        label(left, y + 0.23, name, 14, family="DejaVu Sans Mono")
        label(left, y + 0.55, meaning, 12, muted)
        label(formula_x, y + 0.39, f"${formula}$", 18)
    label(left, 7.09, "KL 在归一化前给每个时间点加同一平滑量", 13, muted)
    label(
        formula_x,
        7.09,
        r"$p_{ct}=\frac{Y_{ct}+\varepsilon}{S_c+T\varepsilon},\quad"
        r"q_{ct}=\frac{\hat{Y}_{ct}+\varepsilon}{\hat{S}_c+T\varepsilon},\quad"
        r"\varepsilon=10^{-6}$",
        15,
    )

    label(left, 7.94, "按通道汇总的指标", 22, teal, weight="bold")
    label(
        left,
        8.40,
        r"固定一个样本和一个通道 $c$，沿时间轴读出一行真实速率 "
        r"$Y_{c1},\ldots,Y_{cT}$。带帽符号表示对预测序列做同样的计算。",
    )
    label(left, 8.89, r"$T=1024$", 16)
    label(3.48, 8.89, "序列长度。每个通道有 1024 个时序位置，每个位置有一个速率值。")
    label(left, 9.35, r"$S_c=\sum_{t=1}^{T}Y_{ct}$", 16)
    label(
        3.48,
        9.35,
        r"通道速率之和。若 $S_c>0$，则 $Y_{ct}/S_c$ 表示第 $t$ 个位置占整条曲线的份额。",
    )
    label(left, 9.83, r"$\mu_c=S_c/T$", 16)
    label(
        3.48,
        9.83,
        r"通道的平均速率，与 $Y_{ct}$ 同单位。速率非负，因此 $\mu_c=0$ 等价于整行全零。",
    )
    label(
        left,
        10.35,
        r"例：真实速率前 512 个位置为 0，后 512 个为 0.2，则 "
        r"$S_c=512\times 0.2=102.4$，$\mu_c=102.4/1024=0.1$。",
        color=teal,
    )
    label(
        left,
        10.70,
        r"下表省略通道下标 $c$，列出一个样本在该通道的分子与分母。"
        r"$\mathbf{1}[\,\cdot\,]$ 在条件成立时取 1，否则取 0。",
        color=muted,
    )
    num_x, den_x = 5.27, 9.20
    label(left, 11.03, "指标 / 含义", color=teal, weight="bold")
    label(num_x, 11.03, r"分子 $n$", color=teal, weight="bold")
    label(den_x, 11.03, r"分母 $d$", color=teal, weight="bold")
    channel_metrics = [
        (
            "macro_nrmse",
            "以真实速率的 RMS 归一化误差",
            r"$\sqrt{\frac{1}{T}\sum_t(\hat{Y}_t-Y_t)^2}$",
            r"\sqrt{\frac{1}{T}\sum_tY_t^2}",
        ),
        ("amplitude_wape", "比较时间平均速率", r"$|\hat{\mu}-\mu|$", r"\mu"),
        (
            "shape_w1",
            "比较速率沿时间轴移动的距离",
            r"$W\ \ (\mu,\hat{\mu}>0)$，否则为 0",
            r"\mathbf{1}[\mu>0,\ \hat{\mu}>0]",
        ),
        (
            "one_silent_fraction",
            "恰有一侧全零的比例",
            r"$\mathbf{1}[(\mu=0)\ \oplus\ (\hat{\mu}=0)]$",
            "1",
        ),
        (
            "silent_target_pred_mean",
            "真实通道全零时的平均预测速率",
            r"$\hat{\mu}\,\mathbf{1}[\mu=0]$",
            r"\mathbf{1}[\mu=0]",
        ),
    ]
    for i, (name, meaning, num, den) in enumerate(channel_metrics):
        y = 11.25 + 0.60 * i
        rule(y)
        label(left, y + 0.17, name, 13, family="DejaVu Sans Mono")
        label(left, y + 0.43, meaning, 11, muted)
        label(num_x, y + 0.29, num, 15)
        label(den_x, y + 0.29, f"${den}$", 15)
    label(
        left,
        14.64,
        r"$W=\frac{1}{T-1}\sum_{k=1}^{T-1}"
        r"\left|\sum_{t=1}^{k}\frac{\hat{Y}_t}{\hat{S}}-\sum_{t=1}^{k}\frac{Y_t}{S}\right|$",
        17,
    )
    label(
        6.08,
        14.64,
        "两侧均有信号时，W 为归一化时间轴上的一阶 Wasserstein 距离。",
        12,
        muted,
    )
    rule(15.08)
    label(
        left,
        15.66,
        r"$M=\frac{1}{|A|}\sum_{c\in A}\frac{\sum_i n_{ic}}{\sum_i d_{ic}},"
        r"\qquad A=\{c:\sum_i d_{ic}>0\}$",
        17,
    )
    label(6.08, 15.41, "按通道跨样本 i 分别求和，再对有效通道等权平均。", 12)
    label(6.08, 15.71, "单样本时只取该样本。没有有效通道时，指标未定义。", 12)
    label(6.08, 16.01, "单个样本的分母为零时，其分子仍参与通道汇总。", 12)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with rc_context(
        {
            "font.family": ["sans-serif"],
            "font.sans-serif": [
                "Source Han Sans CN",
                "Noto Sans CJK JP",
                "Microsoft YaHei",
                "PingFang SC",
                "DejaVu Sans",
            ],
            "text.usetex": False,
        }
    ):
        draw_metrics().savefig(args.output, dpi=200)
    print(args.output)


if __name__ == "__main__":
    main()
