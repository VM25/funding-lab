from typing import Any

import pytest
from config_testing import CONFIG_DIR, FUND_PRESETS, reference_config, with_inventory
from pydantic import ValidationError

from marginbound.config.schema import (
    ConfigError,
    CostLevel,
    FundConfig,
    RegimeSet,
    load_fund_config,
    load_regime_set,
)


@pytest.fixture
def reference() -> FundConfig:
    return reference_config()


@pytest.mark.parametrize("preset", FUND_PRESETS)
def test_fund_preset_json_round_trip(preset: str) -> None:
    config = load_fund_config(CONFIG_DIR / f"{preset}.json")
    assert FundConfig.model_validate_json(config.model_dump_json()) == config


def test_regime_preset_json_round_trip() -> None:
    regimes = load_regime_set(CONFIG_DIR / "regimes.json")
    assert RegimeSet.model_validate_json(regimes.model_dump_json()) == regimes
    assert [regime.name for regime in regimes.regimes] == ["normal", "tightened", "severe"]
    severe = regimes.regime("severe")
    assert severe.repo_haircut == 0.10
    assert severe.ia_multiplier == 1.5
    assert severe.liquidation_cost is CostLevel.SEVERE
    assert not severe.term_renewal


def _inventory(reference: FundConfig) -> list[dict[str, Any]]:
    return [entry.model_dump(mode="json") for entry in reference.inventory]


def test_duplicate_inventory_entry_is_rejected(reference: FundConfig) -> None:
    inventory = _inventory(reference)
    inventory.append(dict(inventory[-2]))
    with pytest.raises(ValidationError, match="duplicate inventory entry"):
        with_inventory(reference, inventory)


def test_negative_inventory_is_rejected(reference: FundConfig) -> None:
    inventory = _inventory(reference)
    inventory[0]["market_value"] = -1.0
    with pytest.raises(ValidationError):
        with_inventory(reference, inventory)


def test_unknown_dealer_and_line_are_rejected(reference: FundConfig) -> None:
    inventory = _inventory(reference)
    inventory[1]["dealer_id"] = "dealer_c"
    with pytest.raises(ValidationError, match="unknown dealer"):
        with_inventory(reference, inventory)
    inventory = _inventory(reference)
    inventory[0]["line_id"] = "T30"
    with pytest.raises(ValidationError, match="unknown line"):
        with_inventory(reference, inventory)


def test_custodian_entry_needs_dealer(reference: FundConfig) -> None:
    inventory = _inventory(reference)
    del inventory[1]["dealer_id"]
    with pytest.raises(ValidationError, match="dealer_id"):
        with_inventory(reference, inventory)


def test_extra_fields_are_forbidden(reference: FundConfig) -> None:
    data = reference.model_dump(mode="json")
    data["repo"]["haircut_override"] = 0.0
    with pytest.raises(ValidationError):
        FundConfig.model_validate(data)


def test_models_are_frozen(reference: FundConfig) -> None:
    with pytest.raises(ValidationError):
        reference.repo.haircut = 0.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("repo", "haircut"), 1.0),
        (("standby", "equity_max_share"), 1.5),
        (("agreements", 0, "close_out", "recovery_rate"), -0.1),
        (("trades", 0, "notional"), 0.0),
        (("time", "start"), "2026-01-05"),
        (("time", "holidays"), ["2026-01-19", "2026-01-01"]),
        (("schema_version",), 2),
    ],
)
def test_field_bounds(reference: FundConfig, path: tuple[str | int, ...], value: Any) -> None:
    data = reference.model_dump(mode="json")
    node: Any = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValidationError):
        FundConfig.model_validate(data)


def test_committed_tranche_needs_maturity(reference: FundConfig) -> None:
    data = reference.model_dump(mode="json")
    data["repo"]["tranches"][1]["maturity"] = None
    with pytest.raises(ValidationError, match="maturity"):
        FundConfig.model_validate(data)


def test_load_errors_are_config_errors(tmp_path: Any) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(ConfigError):
        load_fund_config(missing)
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_fund_config(broken)
    with pytest.raises(ConfigError):
        load_fund_config(CONFIG_DIR / "regimes.json")
