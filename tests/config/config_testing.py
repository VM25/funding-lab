"""Helpers shared by the configuration tests."""

from functools import cache
from pathlib import Path
from typing import Any

from marginbound.config.schema import FundConfig, load_fund_config

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
GRID_DIR = CONFIG_DIR / "grid"
CONTROL_PATH = CONFIG_DIR / "control.json"
LATTICE_PATH = CONFIG_DIR / "lattice.json"
REGIMES_PATH = CONFIG_DIR / "regimes.json"
FUND_PRESET_PATHS = (
    CONFIG_DIR / "reference.json",
    CONTROL_PATH,
    *sorted(GRID_DIR.glob("*.json")),
)

SCALED_KEYS = frozenset(
    {
        "opening_cash",
        "opening_market_value",
        "market_value",
        "notional",
        "principal",
        "opening_accrued_interest",
        "cap_headroom",
        "amount",
        "opening_drawn",
        "limit",
        "threshold",
        "minimum_transfer_amount",
        "rounding",
        "call_threshold",
    }
)


@cache
def reference_config() -> FundConfig:
    """The reference configuration preset."""
    return load_fund_config(CONFIG_DIR / "reference.json")


def with_inventory(config: FundConfig, inventory: list[dict[str, Any]]) -> FundConfig:
    """Copy of a configuration with its inventory replaced and revalidated."""
    data = config.model_dump(mode="json")
    data["inventory"] = inventory
    return FundConfig.model_validate(data)


def _scale(node: Any, factor: float) -> Any:
    if isinstance(node, dict):
        return {
            key: value * factor
            if key in SCALED_KEYS and isinstance(value, float)
            else _scale(value, factor)
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_scale(item, factor) for item in node]
    return node


def scaled(config: FundConfig, factor: float) -> FundConfig:
    """Copy with every market value, principal, notional, limit and threshold scaled."""
    return FundConfig.model_validate(_scale(config.model_dump(mode="json"), factor))
