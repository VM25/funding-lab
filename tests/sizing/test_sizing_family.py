"""Fixed configuration family built from the reference."""

from sizing_testing import reference_config

from marginbound.sizing.family import FAMILY, REFERENCE_LABEL, configuration_family


def test_sizing_family_is_the_six_fixed_configurations() -> None:
    assert FAMILY == (
        "lev14-cash10",
        "lev24-cash10",
        "lev44-cash10",
        "lev64-cash10",
        "lev14-cash5",
        "lev14-cash20",
    )
    assert REFERENCE_LABEL == "lev14-cash10"


def test_sizing_family_members_are_built_from_the_reference() -> None:
    members = configuration_family(reference_config())
    assert [m.label for m in members] == list(FAMILY)
    assert [(m.leverage, m.cash) for m in members] == [
        (1.4, 10.0),
        (2.4, 10.0),
        (4.4, 10.0),
        (6.4, 10.0),
        (1.4, 5.0),
        (1.4, 20.0),
    ]
    assert all(m.config.opening_cash == m.cash for m in members)
