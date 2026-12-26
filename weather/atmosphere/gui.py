"""Desktop controls, altitude maps and sounding profiles for ERF."""

from datetime import datetime
import json
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from ..config import ROOT, SEASONS, RunConfig
from .archive import AtmosphereRun
from .config import Atmosphere3DConfig
from .plotting import draw_map


class AtmosphereViewer:
    def __init__(self, root, directory):
        self.root, self.run = root, AtmosphereRun(directory)
        self.point = None
        root.title("Midgard · experimental 3D atmosphere")
        root.geometry("1120x820")
        panel = ttk.Frame(root, padding=12)
        panel.pack(fill="both", expand=True)
        ttk.Label(
            panel,
            text="Local atmosphere · prescribed large-scale boundaries · graupel is not a hail prediction",
        ).pack(anchor="w")
        controls = ttk.Frame(panel)
        controls.pack(fill="x", pady=8)
        self.field = tk.StringVar(value="temperature")
        self.altitude = tk.StringVar(value="lowest layer")
        self.field_box = ttk.Combobox(
            controls, textvariable=self.field, state="readonly", width=25
        )
        self.field_box.pack(side="left")
        self.field_box.bind("<<ComboboxSelected>>", lambda _: self.redraw())
        ttk.Label(controls, text="Altitude (m MSL)").pack(side="left", padx=8)
        altitude = ttk.Combobox(
            controls,
            textvariable=self.altitude,
            values=("lowest layer", "500", "1000", "2000", "5000", "10000"),
            width=15,
        )
        altitude.pack(side="left")
        altitude.bind("<<ComboboxSelected>>", lambda _: self.change_altitude())
        altitude.bind("<Return>", lambda _: self.change_altitude())
        ttk.Button(controls, text="Point profile", command=self.profile).pack(
            side="left", padx=8
        )
        ttk.Button(controls, text="Save image", command=self.save_image).pack(
            side="left"
        )
        self.status = tk.StringVar(
            value="Click a map point for its atmospheric column."
        )
        ttk.Label(panel, textvariable=self.status, wraplength=1050).pack(anchor="w")
        self.figure = Figure(figsize=(10, 6))
        self.canvas = FigureCanvasTkAgg(self.figure, master=panel)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, panel)
        self.index = tk.IntVar(value=0)
        self.slider = tk.Scale(
            panel,
            from_=0,
            to=0,
            orient="horizontal",
            variable=self.index,
            command=lambda _: self.redraw(),
        )
        self.slider.pack(fill="x")
        self.canvas.mpl_connect("button_press_event", self.click)
        self.change_altitude()

    def selected_altitude(self):
        if self.altitude.get() == "lowest layer":
            return None
        value = float(self.altitude.get())
        if not np.isfinite(value):
            raise ValueError("Altitude must be finite")
        return value

    def change_altitude(self):
        try:
            altitude = self.selected_altitude()
            self.times = self.run.times("surface" if altitude is None else "volume")
            if not self.times:
                self.status.set("No completed snapshots for this view yet.")
                return
            fields = self.run.read(
                self.times[0], "surface" if altitude is None else "volume"
            )
            self.field_box.configure(values=tuple(fields))
            if self.field.get() not in fields:
                self.field.set("temperature")
            self.index.set(min(self.index.get(), len(self.times) - 1))
            self.slider.configure(to=len(self.times) - 1)
            self.redraw()
        except ValueError as exc:
            messagebox.showerror("Altitude", str(exc), parent=self.root)

    def redraw(self):
        if not getattr(self, "times", ()):
            return
        try:
            seconds = self.times[min(self.index.get(), len(self.times) - 1)]
            altitude = self.selected_altitude()
            self.axis = draw_map(
                self.run, self.figure, seconds, self.field.get(), altitude, self.point
            )
            self.status.set(
                f"Saved time {seconds:g} s · {self.run.metadata['status']} · click to select a profile"
            )
            if self.point:
                values = self.run.query(
                    *self.point, seconds=seconds, altitude_m=altitude
                )
                self.status.set(
                    f"{seconds:g} s · {values['temperature']-273.15:.1f} °C · RH {values['relative_humidity']:.0f}% · wind {values['wind_speed']*3.6:.1f} km/h · vertical wind {values['w']:.2f} m/s · height {values['height_msl']:.0f} m MSL"
                )
            self.canvas.draw_idle()
        except (ValueError, KeyError) as exc:
            self.status.set(str(exc))
            self.canvas.draw_idle()

    def click(self, event):
        if event.inaxes is not getattr(self, "axis", None) or self.toolbar.mode:
            return
        try:
            self.run.grid_at(event.xdata, event.ydata)
        except ValueError:
            return
        self.point = (event.xdata, event.ydata)
        self.redraw()

    def profile(self):
        if self.point is None:
            self.status.set("Select a map point first.")
            return
        seconds = self.times[self.index.get()]
        # Profiles are only shown at actually saved volume times.
        if seconds not in self.run.times("volume"):
            self.status.set(
                "Choose an altitude view and saved volume time for a profile."
            )
            return
        p = self.run.profile(*self.point, seconds)
        window = tk.Toplevel(self.root)
        window.title(
            f"Column at {self.point[0]:.3f}, {self.point[1]:.3f} · {seconds:g} s"
        )
        fig = Figure(figsize=(10, 6))
        axes = fig.subplots(1, 3, sharey=True)
        z = p["height_msl"] / 1000
        axes[0].plot(p["temperature"] - 273.15, z)
        axes[0].set(xlabel="Temperature (°C)", ylabel="Height MSL (km)")
        axes[1].plot(p["relative_humidity"], z)
        axes[1].set(xlabel="Relative humidity (%)")
        for k in ("u", "v", "w"):
            axes[2].plot(p[k], z, label=k)
        axes[2].set(xlabel="Wind components (m/s)")
        axes[2].legend()
        canvas = FigureCanvasTkAgg(fig, master=window)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(canvas, window)
        canvas.draw()

    def save_image(self):
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".png")
        if path:
            self.figure.savefig(path, dpi=150)


class AtmosphereLauncher:
    def __init__(self, root):
        self.root = root
        self.cancel = Event()
        self.results = Queue()
        self.worker = None
        root.title("Aschammeli · 3D weather")
        root.protocol("WM_DELETE_WINDOW", self.close)

        defaults = Atmosphere3DConfig()
        self.world_fields = (
            ("region", "Region", str),
            ("season", "Season", str),
            ("d20", "D20", int),
            ("km_per_unit", "World scale (km per unit)", float),
            ("elevation_metres", "Maximum terrain elevation (m)", float),
        )
        self.run_fields = (
            ("centre_x", "Centre x (blank uses region)", float),
            ("centre_y", "Centre y (blank uses region)", float),
            ("hours", "Simulated hours", float),
            ("width_km", "Domain width (km)", float),
            ("spacing_km", "Horizontal spacing (km)", float),
            ("levels", "Vertical layers", int),
            ("top_m", "Model top (m MSL)", float),
            ("sounding", "Initial sounding", str),
            ("seed", "Perturbation seed", int),
            ("ranks", "MPI processes", int),
            ("surface_interval_s", "Surface output interval (s)", int),
            ("volume_interval_s", "Volume output interval (s)", int),
            ("checkpoint_interval_s", "Checkpoint interval (s)", int),
            ("engine_path", "ERF executable", str),
        )
        geography = json.loads(Path(defaults.world.geography_config).read_text())
        choices = {
            "region": tuple(geography["LOCAL_REGIONS"]),
            "season": SEASONS,
            "sounding": ("d20", "fair", "storm"),
        }
        form = ttk.Frame(root, padding=12)
        form.pack(fill="both", expand=True)
        form.columnconfigure(1, weight=1)
        self.values = {}
        for row, (name, label, _) in enumerate(self.world_fields + self.run_fields):
            default = getattr(defaults.world, name, getattr(defaults, name, None))
            self.values[name] = tk.StringVar(
                value="" if default is None else str(default)
            )
            ttk.Label(form, text=label).grid(
                row=row, column=0, sticky="w", padx=(0, 12)
            )
            if name in choices:
                field = ttk.Combobox(
                    form,
                    values=choices[name],
                    textvariable=self.values[name],
                    state="readonly",
                )
            else:
                field = ttk.Entry(form, textvariable=self.values[name], width=38)
            field.grid(row=row, column=1, sticky="ew", pady=2)

        actions = ttk.Frame(root, padding=(12, 0, 12, 8))
        actions.pack(fill="x")
        self.start_button = ttk.Button(actions, text="Run forecast", command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(
            actions, text="Cancel forecast", command=self.cancel.set, state="disabled"
        )
        self.stop_button.pack(side="left", padx=8)
        ttk.Button(actions, text="Open saved forecast", command=self.open).pack(
            side="left"
        )
        self.status = tk.StringVar()
        ttk.Label(root, textvariable=self.status, padding=(12, 0, 12, 8)).pack(
            anchor="w"
        )

    def start(self):
        from .backend import ERFBackend

        try:
            world = RunConfig(
                **{
                    name: kind(self.values[name].get())
                    for name, _, kind in self.world_fields
                }
            )
            fields = {}
            for name, _, kind in self.run_fields:
                value = self.values[name].get().strip()
                fields[name] = (
                    None
                    if name in ("centre_x", "centre_y") and not value
                    else kind(value)
                )
            config = Atmosphere3DConfig(world=world, **fields)
        except ValueError as exc:
            messagebox.showerror("Forecast settings", str(exc), parent=self.root)
            return

        output = ROOT / "runs" / datetime.now().strftime("3d-%Y%m%d-%H%M%S-%f")
        self.cancel.clear()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status.set("Preparing forecast…")

        def run():
            try:
                ERFBackend(config).run(
                    output,
                    progress=lambda seconds, total: self.results.put(
                        (
                            "progress",
                            f"Simulated {seconds / 3600:.2f} of {total / 3600:g} hours",
                        )
                    ),
                    cancel=self.cancel.is_set,
                )
                self.results.put(("saved", output))
            except Exception as exc:
                self.results.put(("error", str(exc)))

        self.worker = Thread(target=run)
        self.worker.start()
        self.root.after(150, self.poll)

    def poll(self):
        try:
            while True:
                event, value = self.results.get_nowait()
                if event == "progress":
                    self.status.set(value)
                    continue
                self.worker = None
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                if event == "saved":
                    self.status.set(f"Saved {value}")
                    self.show_run(value)
                else:
                    self.status.set("Forecast stopped")
                    messagebox.showerror("Forecast failed", value, parent=self.root)
        except Empty:
            pass
        if self.worker is not None:
            self.root.after(150, self.poll)

    def close(self):
        if self.worker is None:
            self.root.destroy()
        else:
            self.cancel.set()
            self.status.set("Stopping forecast and saving complete output…")

    def open(self):
        directory = filedialog.askdirectory(
            parent=self.root, title="Open a saved 3D forecast"
        )
        if directory:
            self.show_run(directory)

    def show_run(self, directory):
        try:
            launch(directory, parent=self.root)
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("Cannot open forecast", str(exc), parent=self.root)


def launch(directory=None, parent=None):
    root = tk.Toplevel(parent) if parent else tk.Tk()
    try:
        app = (
            AtmosphereLauncher(root)
            if directory is None
            else AtmosphereViewer(root, directory)
        )
    except Exception:
        root.destroy()
        raise
    root._midgard_app = app
    if parent is None:
        root.mainloop()
    return app
