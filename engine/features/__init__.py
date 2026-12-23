"""
Feature Engineering Module

Moved from ``src/features/`` on 2026-09-17 (Track F; DECISIONS.md D2 update).
``technical.py`` and ``volatility.py`` have engine / data-layer consumers; the
other seven modules serve only the research feature pipeline
(``data/feature_pipeline.py``) and its tests.

Layer 2 of the original data architecture - where edge lives.

Modules:
- volatility: RV estimators, IV metrics
- technical: Price-based indicators
- options: Flow features, Greeks
- dynamics: CHANGE-based features (ΔOI, ΔIV) - THE EDGE
- vol_edge: Volatility mispricing (IV vs RV) - THE CORE
- assignment: Assignment risk modeling
- events: Earnings and macro event features
- regime: Market regime detection
- labels: Training labels for ML

This package file re-exports nothing: import from the module itself, for
example ``from engine.features.volatility import VolatilityFeatures``.
"""
