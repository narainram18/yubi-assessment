"""Vectorized float64 NumPy batch pricing engine (Phase 4).

Evaluates padded cash-flow matrices with explicit validity masks and fixed
summation order to guarantee bit-identical determinism and numerical parity
within declared tolerances against the Decimal reference engine.
"""
