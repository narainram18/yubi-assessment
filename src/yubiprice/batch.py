"""Batch pricing orchestrator with per-row failure isolation (Phase 4).

Isolates invalid rows using structured ``BatchRowError`` payloads so a single
malformed term sheet never poisons an entire batch.
"""
