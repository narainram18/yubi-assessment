"""Authoritative Decimal bond pricing engine (Phase 2).

Uses ``decimal.Decimal`` with explicit context precision (never ``float``) for
dirty price ``P_dirty = sum(CF_k / (1 + y/f)^(w + k - 1))``, accrued interest
``AI = F * c * YearFrac(p, s)``, and clean price ``P_clean = P_dirty - AI``.
"""
