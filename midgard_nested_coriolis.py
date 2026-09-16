"""Midgard weather entry point. Run without arguments for the desktop viewer.

The original two-grid experiment is preserved in experiments/.
Geometry constants remain readable by the geography builder without imports.
"""

WORLD_RADIUS = 128.0
GLOBAL_CELL_SIZE = 4.0
GLOBAL_DT = 1.0  # one simulated hour; internal steps can be shorter
REFINE_RATIO = 4
CONTINENT_DX = GLOBAL_CELL_SIZE / REFINE_RATIO
CONTINENT_DY = CONTINENT_DX
CONTINENT_NX = 90
CONTINENT_NY = 61
CONTINENT_X0 = -45.0
CONTINENT_Y0 = -17.0

if __name__ == "__main__":
    from weather.cli import main

    main()
