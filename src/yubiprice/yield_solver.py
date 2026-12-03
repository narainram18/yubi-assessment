"""Yield-to-maturity root finder (Phase 3).

Solves ``P_dirty(y) - target = 0`` via expanding bracketed Brent's method
with Newton-Raphson polishing to tolerance ``1e-12``. Handles negative and
near-zero yields and raises ``NonConvergence`` with solver diagnostics.
"""
