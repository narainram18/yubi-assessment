"""Zero-coupon curve construction and Z-spread solver (Phase 5, P1).

Supports linear interpolation on zero rates and log-linear interpolation on
discount factors ``DF(t)``. Spread pricing uses continuous compounding over
the zero curve: ``P = sum(CF_k * DF(t_k) * exp(-z * t_k))``, which differs
from periodic-compounding YTM.
"""
