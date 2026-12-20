"""Prediction scoring and experiment summaries."""

RATE_METRICS = ("log1p_rmse", "log1p_rmse_per_ch", "total_rate_logratio", "shape_kl")
CHANNEL_METRICS = (
    "macro_nrmse",
    "amplitude_wape",
    "shape_w1",
    "one_silent_fraction",
    "silent_target_pred_mean",
)
METRICS = RATE_METRICS + CHANNEL_METRICS
