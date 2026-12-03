"""Deterministic cash-flow generation from bond term sheets and schedules (Phase 2).

Computes remaining coupon and principal cash flows ``CF_k = Interest_k + Principal_k``
with ``Interest_k = OutstandingPrincipal_{k-1} * c / f`` (or stub fraction) in
exact ``Decimal`` arithmetic.
"""
