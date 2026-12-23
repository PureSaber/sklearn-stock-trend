import pandas as pd
import pytest

from stock_trend.dataset import build_labeled_frame, time_series_split
from stock_trend.features import get_feature_columns
from stock_trend.purged_cv import tuning_options


def test_change_future_prices_keeps_training_inputs_identical(sample_ohlcv):
    config = {"label": {"forward_days": 5}}

    def split(data):
        frame = build_labeled_frame(data, config)
        columns = get_feature_columns(frame)
        assert "label_end" not in columns
        x, _, y, _, test = time_series_split(frame, columns, 0.2)
        assert frame.loc[x.index, "label_end"].max() < test.iloc[0]
        return x, y, test.iloc[0]

    x, y, start = split(sample_ohlcv)
    sample_ohlcv.loc[sample_ohlcv.date >= start, "close"] *= 1.5
    other, targets, _ = split(sample_ohlcv)
    pd.testing.assert_frame_equal(x, other)
    pd.testing.assert_series_equal(y, targets)


@pytest.mark.parametrize("horizon", [0, -1, True])
def test_invalid_label_horizon(horizon, sample_ohlcv):
    with pytest.raises(ValueError):
        build_labeled_frame(sample_ohlcv, {"label": {"forward_days": horizon}})


def test_configured_cv_cannot_shorten_gap():
    assert (
        tuning_options({"label": {"forward_days": 10}, "tuning": {"label_horizon": 2}})[
            "label_horizon"
        ]
        == 10
    )


def test_threshold_selection_and_saved_boundary(tmp_path, monkeypatch, sample_ohlcv):
    from stock_trend.backtest import run_backtest
    from stock_trend.evaluate import run_evaluation
    from stock_trend.train import run_training

    monkeypatch.setattr("stock_trend.dataset.load_or_fetch", lambda **_: sample_ohlcv)
    cfg = {
        "symbol": "SAMPLE",
        "start_date": "2023-01-01",
        "end_date": "2023-06-30",
        "features": {"ma_windows": [5, 20]},
        "label": {"forward_days": 5},
        "model": {"type": "random_forest", "random_state": 1, "n_estimators": 6, "test_size": 0.2},
        "symbol_tuning": {"tune_proba_threshold": True, "val_ratio": 0.25},
        "tuning": {"enabled": True},
        "backtest": {"save_plot": False},
    }
    sizes = []

    def tune(x, y, *args):
        sizes.append(len(x))
        return {"max_depth": 3}, 0.4

    monkeypatch.setattr("stock_trend.train.run_tuning", tune)
    metrics = run_training(cfg, tmp_path)
    assert sizes == [int(metrics["train_samples"] * 0.75) - 5]
    assert run_evaluation(cfg, tmp_path)["split_audit"]["status"] == "verified_boundary"
    cfg["label"]["forward_days"] = 3
    with pytest.raises(ValueError, match="Retrain"):
        run_backtest(cfg, tmp_path)
