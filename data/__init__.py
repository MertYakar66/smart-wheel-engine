"""
The data package: loaders for the data root, the data-quality framework, and the
research data pipeline.

This file re-exports nothing: import from the module itself, for example
``from data.quality import DataQualityFramework``. Importing one module then loads
only what that module needs (the decision path imports ``data.quality`` for its
chain-quality gate).

- ``bloomberg_loader``, ``consolidated_loader``, ``broad_pull_loaders``: the
  Bloomberg exports under the data root (DECISIONS.md D31); the Terminal is gone,
  so they are frozen (D29).
- ``bloomberg``, ``bloomberg_import``: the old Terminal connector and its import
  path, kept as they are.
- ``quality``: data contracts, validation and the chain-quality gate.
- ``schemas``: the Pydantic schemas ``quality`` validates against.
- ``pipeline``, ``orchestrator``, ``feature_pipeline``, ``feature_store``,
  ``observability``: the research data pipeline, off the decision path (D10).
"""
