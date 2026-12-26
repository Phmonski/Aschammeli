# Project scripts

- `setup-linux.sh` installs the Python environment.
- `build_erf.py` builds the pinned ERF engine and archive extractor.
- `build_geography.py` rebuilds runtime geography from the source maps.
- `erf/` contains the 3D experiments, validation, and Earth comparisons. See the [3D guide](../ATMOSPHERE_3D.md) for commands.
- `prepare_share.py` packages the source and prepared geography into a ZIP.

Run the scripts from the project root. Local forecasts and run inputs are under
`runs/`.
