"""Purged and embargo time-series cross-validation."""

from __future__ import annotations

from sklearn.model_selection import BaseCrossValidator, TimeSeriesSplit


class PurgedTimeSeriesSplit(BaseCrossValidator):
    """Expanding past-only folds. Reserve a label gap plus an optional safety gap.

    There is no training tail after validation. Gap sizes count observations,
    conservative when missing feature rows have been removed.
    """

    def __init__(
        self,
        n_splits: int = 5,
        *,
        label_horizon: int = 5,
        embargo_days: int = 5,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        self.n_splits = n_splits
        self.label_horizon = label_horizon
        self.embargo_days = embargo_days

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        for size in (self.label_horizon, self.embargo_days):
            if type(size) is not int or size < 0:
                raise ValueError("Gaps must be non-negative integers")
        yield from TimeSeriesSplit(
            n_splits=self.n_splits, gap=self.label_horizon + self.embargo_days
        ).split(X)


def tuning_options(config: dict) -> dict:
    """An explicit tuning horizon may widen, never shorten, the label gap."""
    options = dict(config.get("tuning", {}))
    horizon = config["label"]["forward_days"]
    configured = options.get("label_horizon", horizon)
    if type(configured) is not int or configured < 0:
        raise ValueError("Invalid tuning.label_horizon")
    options["label_horizon"] = max(horizon, configured)
    return options
