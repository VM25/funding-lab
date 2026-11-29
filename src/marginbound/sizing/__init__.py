"""First-order liquidity sizing of the fund's daily cash and collateral demands.

A vectorised model of the contractual cash and collateral demands of each day against the
same-day resources, used to compare configurations and as an approximate cross-check.

Stated simplifications: linear valuation; no interest, fees or coupons; no rounding of
transfers; no release of excess collateral; no dealer default; a constant overnight
rate; margin received and posted netted per dealer.
"""
