"""Day-count fraction calculations (Phase 1).

Supports registry-driven conventions: ``30/360 US``, ``30E/360``, ``ACT/360``,
``ACT/365F``, ``ACT/ACT ISDA``, and ``ACT/ACT ICMA``.
Accrued interest follows ``AI = F * c * YearFrac(p, s)``.
"""
