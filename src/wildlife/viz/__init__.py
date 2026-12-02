"""Optional live visualisation of ParkModel (Solara). Deleting this package leaves the model untouched.

``state`` is pure NumPy (no Solara); ``web`` and ``compare`` are the Solara apps and are the only modules
that import ``solara`` / ``mesa.visualization``. Nothing here is imported by the core package.
"""
