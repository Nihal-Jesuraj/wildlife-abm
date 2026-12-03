"""Optional live visualisation of ParkModel (Streamlit). Deleting this package leaves the model untouched.

``state`` is pure NumPy (no Streamlit); ``web`` and ``compare`` are the Streamlit pages and are the only
modules that import ``streamlit``. Nothing here is imported by the core package.
"""
