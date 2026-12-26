"""Render altitude slices from a saved 3D atmosphere."""

from .archive import UNITS


def draw_map(run, figure, seconds, field, altitude_m=None, point=None):
    figure.clear()
    axis = figure.add_subplot(111)
    values = run.slice(seconds, field, altitude_m)
    title = field.replace("_", " ")
    label = UNITS.get(field, "1")
    if field == "temperature":
        values = values - 273.15
        label = "°C"
    image = axis.imshow(
        values,
        origin="lower",
        extent=run.terrain["extent"],
        cmap="coolwarm" if field in ("temperature", "w") else "viridis",
    )
    figure.colorbar(image, ax=axis, label=label)
    water = run.terrain["surface_water"]
    if water.min() < 0.5 < water.max():
        axis.contour(
            run.terrain["x"],
            run.terrain["y"],
            water,
            levels=[0.5],
            colors="black",
            linewidths=0.5,
        )
    if point:
        axis.plot(*point, "+", color="black")
    vertical = "lowest model layer" if altitude_m is None else f"{altitude_m:g} m MSL"
    axis.set(
        title=f"{title} · {vertical} · {seconds/3600:.2f} h",
        xlabel="Midgard x · east",
        ylabel="Midgard y · north",
    )
    return axis
