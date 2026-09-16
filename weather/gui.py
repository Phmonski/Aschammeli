"""Tk desktop front end. Simulations and exports run in a separate process."""

from datetime import datetime
import json
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.patches import Rectangle

from .config import ROOT, RunConfig, SEASONS, DEFAULT_KM_PER_UNIT
from .results import WeatherRun
from .plotting import WeatherMap, FIELDS, available_fields
from .version import APP_TITLE

SOLAR_LABELS = {
    "start_hour": "Start clock hour (0–24)",
    "sun_orbit_radius": "Sun orbit radius (map units)",
    "sun_patch_radius": "Light footprint radius (map units)",
    "sun_mean_y": "Mean north position (map units)",
    "sun_seasonal_shift": "Seasonal north/south shift (map units)",
    "sun_tilt_degrees": "Maximum seasonal tilt (degrees, <45)",
    "sun_edge_fraction": "Twilight edge fraction (0–1)",
    "sun_year_days": "Days per year",
    "solar_land_heating": "Land heating at full light (K/hour)",
    "solar_water_heating": "Water heating at full light (K/hour)",
    "land_thermal_hours": "Land response time (hours)",
    "water_thermal_hours": "Water response time (hours)",
    "cloud_shading": "Full-cloud sunlight reduction (0–1)",
    "cloud_night_insulation": "Full-cloud night cooling reduction (0–1)",
}
WEATHER_LABELS = {
    "d20_influence": "D20 weather bias (0–0.15; 0 = initial conditions only)",
    "prevailing_wind_kmh": "Optional global circulation (km/h; 0 = off)",
    "wind_drag_scale": "Wind drag multiplier (0 = no drag)",
    "moisture_column_kg_m2": "Effective moist air column (kg/m²)",
    "circulation_hours": "Optional global wind response (hours)",
    "synoptic_strength": "Upper-air disturbance strength (hPa/hour)",
    "thermal_pressure_strength": "Thermal pressure response (hPa/K/hour)",
    "convection_strength": "Convective release multiplier (0 = off)",
    "weather_seed": "Future weather seed (integer)",
    "portal_strength": "Tuomela heat-sink multiplier (0 = off)",
    "portal_temperature_c": "Tuomela portal temperature (°C)",
    "portal_cooling_hours": "Tuomela cooling time (hours)",
}


class WeatherApp:
    def __init__(self, root, directory=None):
        self.root, self.run, self.plot, self.point = root, None, None, None
        self.process = None
        self.busy = False
        self.messages = queue.Queue()
        self.playing = False
        self.closed = False
        self.solar_settings = {key: getattr(RunConfig(), key) for key in SOLAR_LABELS}
        self.weather_settings = {
            key: getattr(RunConfig(), key) for key in WEATHER_LABELS
        }
        root.title(f"{APP_TITLE} · Dungeon Master's Atlas")
        root.geometry("1320x880")
        root.minsize(1000, 700)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f4f1e9")
        style.configure("TLabel", background="#f4f1e9")
        outer = ttk.Frame(root, padding=12)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text=APP_TITLE, font=("TkDefaultFont", 19, "bold")).pack(
            anchor="w"
        )
        ttk.Label(
            outer,
            text="Choose the party’s region and roll a D20: low rolls favor harsh weather, high rolls favor fair weather.",
        ).pack(anchor="w", pady=(2, 12))
        controls = ttk.Frame(outer)
        controls.pack(fill="x")
        raw = json.loads((ROOT / "geography_config.json").read_text())
        self.region_names = list(raw["LOCAL_REGIONS"])
        self.region = tk.StringVar(value="alba_chryseia")
        self.season = tk.StringVar(value="spring")
        self.d20, self.hours = tk.StringVar(value="10"), tk.StringVar(value="24")
        self.resolution = tk.StringVar(value="1")
        self.scale, self.elevation = tk.StringVar(
            value=str(DEFAULT_KM_PER_UNIT)
        ), tk.StringVar(value="4500")
        for col, (label, var, options, width) in enumerate(
            [
                ("Party region", self.region, self.region_names, 25),
                ("Season", self.season, SEASONS, 10),
                ("D20", self.d20, None, 5),
                ("Hours", self.hours, None, 6),
                ("Grid multiplier¹", self.resolution, ("1", "2", "4"), 5),
                ("km / unit", self.scale, None, 8),
                ("Peak metres²", self.elevation, None, 8),
            ]
        ):
            ttk.Label(controls, text=label).grid(
                row=0, column=col, sticky="w", padx=(0, 10)
            )
            widget = (
                ttk.Combobox(
                    controls,
                    textvariable=var,
                    values=options,
                    state="readonly",
                    width=width,
                )
                if options
                else ttk.Entry(controls, textvariable=var, width=width)
            )
            widget.grid(row=1, column=col, sticky="w", padx=(0, 10))
        actions = ttk.Frame(outer)
        actions.pack(fill="x", pady=10)
        self.run_button = ttk.Button(
            actions, text="Generate weather", command=self.generate
        )
        self.run_button.pack(side="left")
        self.cancel_button = ttk.Button(
            actions, text="Cancel", command=self.cancel, state="disabled"
        )
        self.cancel_button.pack(side="left", padx=5)
        self.open_button = ttk.Button(
            actions, text="Open saved run…", command=self.open_run
        )
        self.open_button.pack(side="left")
        self.export_button = ttk.Button(
            actions, text="Export animation…", command=self.export, state="disabled"
        )
        self.export_button.pack(side="left", padx=5)
        self.sun_button = ttk.Button(
            actions, text="Sun settings…", command=self.edit_sun
        )
        self.sun_button.pack(side="left")
        self.weather_button = ttk.Button(
            actions, text="Weather settings…", command=self.edit_weather
        )
        self.weather_button.pack(side="left", padx=5)
        self.progress = ttk.Progressbar(actions, length=170, mode="determinate")
        self.progress.pack(side="right")
        self.status = tk.StringVar(
            value="Ready · ¹ 1 = full detail, 4 = quick preview · ² inferred altitude scale"
        )
        ttk.Label(outer, textvariable=self.status).pack(anchor="w")
        display = ttk.Frame(outer)
        display.pack(fill="x", pady=(8, 0))
        self.field, self.view = tk.StringVar(value="temperature"), tk.StringVar(
            value="continental"
        )
        for label, var, values in (
            ("Layer", self.field, list(FIELDS)),
            ("View", self.view, ("global", "continental", "local")),
        ):
            ttk.Label(display, text=label).pack(side="left", padx=(0, 6))
            box = ttk.Combobox(
                display, textvariable=var, values=values, state="readonly", width=19
            )
            box.pack(side="left", padx=(0, 15))
            box.bind("<<ComboboxSelected>>", lambda e: self.redraw())
            if var is self.field:
                self.field_box = box
        self.figure = Figure(figsize=(11, 6), facecolor="#f4f1e9")
        self.canvas = FigureCanvasTkAgg(self.figure, master=outer)
        self.canvas.get_tk_widget().configure(height=200, width=500)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, outer, pack_toolbar=False)
        self.toolbar.pack(side="bottom", fill="x", before=self.canvas.get_tk_widget())
        self.canvas.mpl_connect("button_press_event", self.click)
        timeline = ttk.Frame(outer)
        timeline.pack(side="bottom", fill="x", pady=(5, 3), before=self.toolbar)
        self.play_button = ttk.Button(
            timeline, text="Play / pause", command=self.play, state="disabled"
        )
        self.play_button.pack(side="left")
        self.hour = tk.IntVar(value=0)
        self.hour_label = tk.StringVar(value="Hour 0")
        ttk.Label(timeline, textvariable=self.hour_label, width=10).pack(
            side="left", padx=8
        )
        self.slider = tk.Scale(
            timeline,
            variable=self.hour,
            from_=0,
            to=1,
            resolution=1,
            orient="horizontal",
            showvalue=False,
            command=lambda value: self.redraw(),
            highlightthickness=0,
            bg="#f4f1e9",
            state="disabled",
        )
        self.slider.pack(side="left", fill="x", expand=True)
        self.description = tk.StringVar(
            value="Click a region on the map to select it. After generation, click any point and choose an hour."
        )
        ttk.Label(
            outer,
            textvariable=self.description,
            font=("TkDefaultFont", 11),
            wraplength=1220,
        ).pack(before=display, anchor="w", pady=8)
        self.phenomena = tk.StringVar(
            value="Weather indicators appear after selecting a point."
        )
        ttk.Label(
            outer,
            textvariable=self.phenomena,
            foreground="#84391d",
            font=("TkDefaultFont", 11, "bold"),
            wraplength=1220,
        ).pack(before=display, anchor="w", pady=(0, 6))
        if directory:
            self.load(directory)
        else:
            self.show_geography()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(150, self.poll)

    def show_geography(self):
        ax = self.figure.add_subplot(111)
        with np.load(
            ROOT / "generated_geography/level1/geography.npz", allow_pickle=False
        ) as data:
            x, y, elev, water = (
                data[k] for k in ("x", "y", "elevation", "surface_water")
            )
        ax.imshow(
            np.ma.masked_where(water >= 0.5, elev),
            origin="lower",
            extent=(x[0] - 0.5, x[-1] + 0.5, y[0] - 0.5, y[-1] + 0.5),
            cmap="terrain",
            vmin=0,
            vmax=1,
        )
        ax.set_facecolor("#b5cede")
        ax.contour(x, y, water, levels=[0.5], colors="#385767", linewidths=0.6)
        self.region_bounds = {}
        for name in self.region_names:
            with np.load(
                ROOT / "generated_geography/level2" / name / "geography.npz",
                allow_pickle=False,
            ) as data:
                rx, ry = data["x"], data["y"]
            a, b, c, d = rx[0] - 0.125, rx[-1] + 0.125, ry[0] - 0.125, ry[-1] + 0.125
            self.region_bounds[name] = (a, b, c, d)
            ax.add_patch(
                Rectangle((a, c), b - a, d - c, fill=False, lw=0.8, edgecolor="#264252")
            )
            ax.text(
                (a + b) / 2,
                (c + d) / 2,
                name.replace("_", "\n").title(),
                ha="center",
                fontsize=8,
                color="#172c38",
                bbox=dict(facecolor="#f4f1e9", alpha=0.8, edgecolor="none", pad=2),
            )
        ax.set(
            title="Select the party’s region",
            xlabel="World x · east",
            ylabel="World y · north",
        )
        self.canvas.draw_idle()

    def edit_sun(self):
        self.edit_settings(
            "Midgard sun and temperature",
            "Seasonal tilt also raises or lowers the orbit's centre.\nClouds shade daylight and slow cooling in darkness.",
            SOLAR_LABELS,
            "solar_settings",
        )

    def edit_weather(self):
        self.edit_settings(
            "Midgard wind and rainfall",
            "Seasonal climate, upper-air disturbances and daytime heat can build new weather.\nD20 sets initial severity; the future weather seed controls later disturbances.\nThese settings apply to newly generated weather; saved forecasts retain their values.",
            WEATHER_LABELS,
            "weather_settings",
        )

    def edit_settings(self, title, description, labels, attribute):
        dialog = tk.Toplevel(self.root)
        dialog.title(title)
        dialog.transient(self.root)
        dialog.grab_set()
        panel = ttk.Frame(dialog, padding=16)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text=description).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 12)
        )
        variables = {}
        for row, (key, label) in enumerate(labels.items(), 1):
            ttk.Label(panel, text=label).grid(
                row=row, column=0, sticky="w", padx=(0, 20), pady=3
            )
            variables[key] = tk.StringVar(value=str(getattr(self, attribute)[key]))
            ttk.Entry(panel, textvariable=variables[key], width=12).grid(
                row=row, column=1
            )

        def save():
            try:
                settings = {
                    key: (int(var.get()) if key == "weather_seed" else float(var.get()))
                    for key, var in variables.items()
                }
                RunConfig(**settings)
            except ValueError as exc:
                messagebox.showerror("Check settings", str(exc), parent=dialog)
                return
            setattr(self, attribute, settings)
            dialog.destroy()

        def defaults():
            for key, var in variables.items():
                var.set(str(getattr(RunConfig(), key)))

        ttk.Button(panel, text="Reset to current defaults", command=defaults).grid(
            row=len(variables) + 1, column=0, pady=(12, 0)
        )
        ttk.Button(panel, text="Apply to next generation", command=save).grid(
            row=len(variables) + 1, column=1, pady=(12, 0)
        )

    def generate(self):
        if self.busy:
            return
        try:
            config = RunConfig(
                region=self.region.get(),
                season=self.season.get(),
                d20=int(self.d20.get()),
                hours=int(self.hours.get()),
                resolution=int(self.resolution.get()),
                km_per_unit=float(self.scale.get()),
                elevation_metres=float(self.elevation.get()),
                **self.solar_settings,
                **self.weather_settings,
            )
        except ValueError as exc:
            messagebox.showerror("Check simulation settings", str(exc))
            return
        output = ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        args = ["run", "--output", str(output)]
        for key in (
            "region",
            "season",
            "d20",
            "hours",
            "resolution",
            "km_per_unit",
            "elevation_metres",
            *SOLAR_LABELS,
            *WEATHER_LABELS,
        ):
            args.extend(["--" + key.replace("_", "-"), str(getattr(config, key))])
        self.progress.configure(maximum=config.hours, value=0)
        self.start_job(args, "run", output)

    def start_job(self, args, kind, path):
        self.busy = True
        self.playing = False
        self.run_button.configure(state="disabled")
        self.open_button.configure(state="disabled")
        self.sun_button.configure(state="disabled")
        self.weather_button.configure(state="disabled")
        self.export_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.status.set(
            "Preparing simulation…" if kind == "run" else "Exporting animation…"
        )

        def worker():
            log = []
            try:
                self.process = subprocess.Popen(
                    [sys.executable, str(ROOT / "aschammeli.py"), *args],
                    cwd=ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                if self.closed:
                    self.process.send_signal(signal.SIGINT)
                for line in self.process.stdout:
                    log.append(line)
                    self.messages.put(("line", line.strip()))
                code = self.process.wait()
                self.messages.put(("done", kind, path, code, "".join(log[-20:])))
            except Exception as exc:
                self.messages.put(("done", kind, path, 1, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            while True:
                event = self.messages.get_nowait()
                if event[0] == "line":
                    self.status.set(event[1])
                    if event[1].startswith("Hour "):
                        self.progress.configure(
                            value=int(event[1].split()[1].split("/")[0])
                        )
                else:
                    _, kind, path, code, log = event
                    self.busy = False
                    self.process = None
                    self.run_button.configure(state="normal")
                    self.open_button.configure(state="normal")
                    self.sun_button.configure(state="normal")
                    self.weather_button.configure(state="normal")
                    self.cancel_button.configure(state="disabled")
                    if kind == "run" and (path / "hour_00000.npz").exists():
                        self.load(path)
                    if code == 0:
                        self.status.set(f"Saved {path}")
                    else:
                        self.status.set("Stopped · completed hours remain available")
                        if "KeyboardInterrupt" not in log:
                            messagebox.showerror("Could not complete task", log[-2500:])
                    self.export_button.configure(
                        state="normal" if self.run else "disabled"
                    )
        except queue.Empty:
            pass
        if not self.closed:
            self.root.after(150, self.poll)

    def cancel(self):
        if self.process and self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            self.status.set("Stopping and preserving completed hours…")

    def open_run(self):
        directory = filedialog.askdirectory(
            title="Choose a saved weather run", initialdir=ROOT / "runs"
        )
        if directory:
            self.load(directory)

    def load(self, directory):
        try:
            run = WeatherRun(directory)
        except (ValueError, OSError, KeyError) as exc:
            messagebox.showerror("Cannot open run", str(exc))
            return
        self.run = run
        saved_config = RunConfig.from_dict(run.metadata["config"])
        self.solar_settings = {key: getattr(saved_config, key) for key in SOLAR_LABELS}
        self.weather_settings = {
            key: getattr(saved_config, key) for key in WEATHER_LABELS
        }
        fields = available_fields(run)
        self.field_box.configure(values=fields)
        if self.field.get() not in fields:
            self.field.set("temperature")
        self.figure.clear()
        self.plot = WeatherMap(self.run, self.figure)
        self.point = None
        self.hour.set(0)
        self.slider.configure(
            to=max(1, self.run.hours), state="normal" if self.run.hours else "disabled"
        )
        self.play_button.configure(state="normal" if self.run.hours else "disabled")
        self.export_button.configure(state="normal")
        for key, var in (
            ("region", self.region),
            ("season", self.season),
            ("d20", self.d20),
            ("hours", self.hours),
            ("resolution", self.resolution),
            ("km_per_unit", self.scale),
            ("elevation_metres", self.elevation),
        ):
            var.set(str(run.metadata["config"][key]))
        self.status.set(
            f"Loaded {self.run.hours} hours · {self.run.metadata['status']} · {directory}"
        )
        self.description.set(
            "Click a map point, then move the hour slider. The finest available grid supplies the weather."
        )
        self.phenomena.set(
            "Select a point for weather indicators · thunder, hail and blizzard signals are estimates."
        )
        self.redraw()

    def redraw(self):
        if not self.run:
            return
        hour = min(self.hour.get(), self.run.hours)
        self.hour_label.set(f"Hour {hour}")
        self.plot.draw(hour, self.field.get(), self.view.get(), self.point)
        if self.point:
            values = self.run.query(*self.point, hour)
            self.phenomena.set(values["phenomena_summary"])
            lighting = (
                f"{'Daylight' if values['daylight'] else 'Dark'} · clear-sky light {values['sunlight']:.0%}. "
                if "daylight" in values
                else ""
            )
            if "cloud_cover" in values:
                lighting += f"Cloud cover ≈{values['cloud_cover']:.0%} · surface light {values['surface_sunlight']:.0%}. "
            self.description.set(
                f"{lighting}{values['summary']}  Humidity {values['relative_humidity']:.0f}% · "
                f"Precipitation {values['precipitation']:.2f} mm/h · total {values['accumulated_precipitation']:.1f} mm · "
                f"elevation ≈{values['elevation']:.0f} m · {values['grid']} grid ({values['resolution_km']:g} km)."
            )
        self.canvas.draw_idle()

    def click(self, event):
        if event.xdata is None or event.ydata is None or self.toolbar.mode:
            return
        if self.run:
            if event.inaxes != self.plot.axis:
                return
            try:
                self.run.grid_at(event.xdata, event.ydata)
            except ValueError:
                return
            self.point = (event.xdata, event.ydata)
            self.redraw()
        elif not self.busy:
            matches = [
                (name, bounds)
                for name, bounds in self.region_bounds.items()
                if bounds[0] <= event.xdata <= bounds[1]
                and bounds[2] <= event.ydata <= bounds[3]
            ]
            if matches:
                name, _ = min(
                    matches,
                    key=lambda item: (event.xdata - (item[1][0] + item[1][1]) / 2) ** 2
                    + (event.ydata - (item[1][2] + item[1][3]) / 2) ** 2,
                )
                self.region.set(name)
                self.status.set(f"Selected {name.replace('_',' ').title()}")

    def play(self):
        self.playing = not self.playing
        if self.playing:
            self.tick()

    def tick(self):
        if self.playing and self.run:
            self.hour.set((self.hour.get() + 1) % (self.run.hours + 1))
            self.redraw()
            self.root.after(350, self.tick)

    def export(self):
        if not self.run or self.busy:
            return
        filename = filedialog.asksaveasfilename(
            title="Export animation",
            defaultextension=".gif",
            filetypes=[("GIF animation", "*.gif"), ("MP4 video", "*.mp4")],
        )
        if filename:
            self.start_job(
                [
                    "animate",
                    str(self.run.directory),
                    filename,
                    "--field",
                    self.field.get(),
                    "--view",
                    self.view.get(),
                ],
                "export",
                Path(filename),
            )

    def close(self):
        self.closed = True
        self.cancel()
        self.root.destroy()


def launch(directory=None):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(
            "The desktop viewer needs a graphical display. Use 'run', 'query', or 'animate' for headless use."
        ) from exc
    WeatherApp(root, directory)
    root.mainloop()
