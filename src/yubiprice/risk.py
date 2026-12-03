"""Interest-rate risk metrics (Phase 3).

Computes Macaulay duration ``D = sum(t_k * PV_k) / P_dirty``, modified duration
``D_mod = D / (1 + y/f)``, analytic convexity, and analytic DV01
``-D_mod * P_dirty * 0.0001``, cross-checked against +-1bp bump DV01.
"""
