import pytest
from config_testing import GRID_DIR, reference_config

from marginbound.config.schedule import independent_amount_requirements
from marginbound.config.schema import FundConfig, load_fund_config


@pytest.fixture
def reference() -> FundConfig:
    return reference_config()


def test_reference_requirements(reference: FundConfig) -> None:
    by_dealer = {item.dealer_id: item for item in independent_amount_requirements(reference)}
    a, b = by_dealer["dealer_a"], by_dealer["dealer_b"]
    assert [c.amount for c in a.components] == pytest.approx([3.00, 0.60], abs=1e-12)
    assert [c.amount for c in b.components] == pytest.approx([1.50, 0.60], abs=1e-12)
    assert a.requirement == pytest.approx(3.60, abs=1e-12)
    assert b.requirement == pytest.approx(2.10, abs=1e-12)


def test_multiplier_scales_requirement(reference: FundConfig) -> None:
    stressed = independent_amount_requirements(reference, multiplier=1.5)
    assert [item.requirement for item in stressed] == pytest.approx([5.40, 3.15], abs=1e-12)
    with pytest.raises(ValueError):
        independent_amount_requirements(reference, multiplier=0.5)


@pytest.mark.parametrize(
    ("label", "dealer_a", "dealer_b"),
    [("lev24-cash10", 4.57, 3.07), ("lev44-cash10", 6.51, 5.01), ("lev64-cash10", 8.45, 6.95)],
)
def test_grid_requirements(label: str, dealer_a: float, dealer_b: float) -> None:
    config = load_fund_config(GRID_DIR / f"{label}.json")
    result = [item.requirement for item in independent_amount_requirements(config)]
    assert result == pytest.approx([dealer_a, dealer_b], abs=1e-12)
