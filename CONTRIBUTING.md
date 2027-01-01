# Contributing

Start with a minimal synthetic reproduction. Use the repository issue tracker for non-sensitive bugs and describe your Python version, package version, operating system, expected result and observed behavior. Never post private predictions or identifiers.

From the source root in a fresh environment run

    python -m pip install -e ".[monitoring]" pandas
    python -m unittest discover -v
    python benchmark.py

For changes to thresholds add a regression at equality and on either side. Preserve baseline outputs. Document numerical changes and measurement scope. For review include a small example, an explanation of the scientific impact, test output and updates to the changelog. Keep customer data, trained weights and environment folders out of changes.
