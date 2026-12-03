"""Primary-issue order-book price elasticity of demand module (Phase 6, P1).

Fits linear demand ``Q = a - b * P`` (with optional logistic alternative),
reports local point elasticity ``e(P) = -b * P / (a - b * P)`` with seeded
bootstrap 95% confidence intervals, retains log-log regression solely as a
local elasticity estimator, and solves for the revenue-maximizing price
(``e = -1``) plus the highest price / lowest coupon clearing target issue size.
"""
