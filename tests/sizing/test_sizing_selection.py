"""Selection rule on constructed grids, one test per branch."""

import pytest

from marginbound.sizing.selection import GridCandidate, SelectionError, select_configurations

LEVERAGES = (1.4, 2.4, 4.4, 6.4)


def _grid(shares: dict[float, float], flat: dict[float, str] | None = None) -> list[GridCandidate]:
    """Twelve points; lev64-cash20 is not constructible; cash-10 points carry shares."""
    candidates = []
    for leverage in LEVERAGES:
        for cash in (5.0, 10.0, 20.0):
            label = f"lev{round(leverage * 10)}-cash{round(cash)}"
            if leverage == 6.4 and cash == 20.0:
                candidates.append(GridCandidate(label, leverage, cash, False, "too little T2"))
                continue
            failure = (flat or {}).get(leverage) if cash == 10.0 else None
            share = shares.get(leverage) if cash == 10.0 and failure is None else None
            candidates.append(GridCandidate(label, leverage, cash, True, "", failure, share))
    return candidates


def test_sizing_selection_below_and_band_with_limit_of_six() -> None:
    """Shares 0.1%, 0.5%, 3%, 60%: keep 2.4x (highest below 1%) and 4.4x (lowest in
    [1%, 50%]); cash axis at 1.4x and 4.4x gives seven, so the last (lev44-cash20) is cut."""
    result = select_configurations(_grid({1.4: 0.001, 2.4: 0.005, 4.4: 0.03, 6.4: 0.6}))
    assert result.retained == (
        "lev14-cash10",
        "lev24-cash10",
        "lev44-cash10",
        "lev14-cash5",
        "lev14-cash20",
        "lev44-cash5",
    )
    assert result.reasons["lev44-cash20"].startswith("not retained: limit of 6")
    assert result.dropped_by_limit == ("lev44-cash20",)
    assert "dropped lev44-cash20 by retention order" in result.statement
    assert result.reasons["lev64-cash20"].startswith("not constructible")
    assert result.reasons["lev64-cash10"].startswith("not retained by the leverage rule")
    assert result.band_observed
    assert len(result.reasons) == 12


def test_sizing_selection_every_leveraged_point_above_half() -> None:
    """Every leveraged share above 50%: the reference is the highest below 1% and the
    lowest leveraged point (2.4x) is kept."""
    result = select_configurations(_grid({1.4: 0.002, 2.4: 0.7, 4.4: 0.9, 6.4: 0.95}))
    assert result.retained == (
        "lev14-cash10",
        "lev24-cash10",
        "lev14-cash5",
        "lev14-cash20",
        "lev24-cash5",
        "lev24-cash20",
    )
    assert "every leveraged share above 50%" in result.reasons["lev24-cash10"]
    assert result.dropped_by_limit == ()
    assert not result.band_observed
    assert "no selection cell" in result.statement


def test_sizing_selection_reference_in_band_and_leveraged_above_half() -> None:
    """Reference 2% (in [1%, 50%], already kept), 2.4x 60%, 4.4x 70%, 6.4x 80%: every
    leveraged share is above 50%, so 2.4x is kept although the band branch also fired on
    the reference; the cash axis then runs at 1.4x and 2.4x."""
    result = select_configurations(_grid({1.4: 0.02, 2.4: 0.6, 4.4: 0.7, 6.4: 0.8}))
    assert result.retained == (
        "lev14-cash10",
        "lev24-cash10",
        "lev14-cash5",
        "lev14-cash20",
        "lev24-cash5",
        "lev24-cash20",
    )
    assert "every leveraged share above 50%" in result.reasons["lev24-cash10"]
    assert result.band_observed


def test_sizing_selection_sets_aside_flat_boundaries() -> None:
    """6.4x fails on the flat path and is set aside; 4.4x (0.4%) is the highest below 1%;
    no share lies in [1%, 50%] and not every leveraged share is above 50%."""
    result = select_configurations(
        _grid({1.4: 0.0, 2.4: 0.002, 4.4: 0.004}, flat={6.4: "day 10 term_repo unmet 250"})
    )
    assert result.retained[:2] == ("lev14-cash10", "lev44-cash10")
    assert result.reasons["lev64-cash10"].startswith("deterministic boundary")
    assert "lev24-cash10" not in result.retained
    assert set(result.retained) == {
        "lev14-cash10",
        "lev44-cash10",
        "lev14-cash5",
        "lev14-cash20",
        "lev44-cash5",
        "lev44-cash20",
    }


def test_sizing_selection_lowest_in_band_and_reference_only_below() -> None:
    """Shares 2% (2.4x) and 2% (4.4x): the band tie goes to the lower leverage, 2.4x; no
    leveraged point is below 1%, so only the reference satisfies that branch."""
    result = select_configurations(_grid({1.4: 0.0005, 2.4: 0.02, 4.4: 0.02, 6.4: 0.2}))
    assert result.retained[:2] == ("lev14-cash10", "lev24-cash10")
    assert "lev44-cash10" not in result.retained


def test_sizing_selection_needs_a_constructible_reference() -> None:
    grid = [c for c in _grid({}) if c.label != "lev14-cash10"]
    with pytest.raises(SelectionError):
        select_configurations(grid)
