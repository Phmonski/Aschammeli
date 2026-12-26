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
from .plotting import (
    MapPlot,
    display_values,
    distance_km,
    draw_section,
    draw_volume,
    field_name,
    map_values,
)


class AtmosphereViewer:
    def __init__(self, root, directory):
        self.root, self.run = root, AtmosphereRun(directory)
        self.root.title(f"Aschammeli · {self.run.directory.name}")
        self.root.geometry("1220x780")
        self.root.minsize(890, 600)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.row = len(self.run.terrain["y"]) // 2
        self.column = len(self.run.terrain["x"]) // 2
        self.stream_times = {
            kind: self.run.times(kind) for kind in ("surface", "volume")
        }
        self.stream_fields = {}
        for kind, times in self.stream_times.items():
            fields = (
                set(self.run.fields(times[0], kind))
                | set(self.run.fields(times[-1], kind))
                if times
                else set()
            )
            if {"qc", "qi"} <= fields:
                fields.add("cloud_condensate")
            self.stream_fields[kind] = {
                field_name(key): key for key in sorted(fields, key=field_name)
            }

        self.altitude_m = min(3000, self.run.metadata["config"]["top_m"] / 2)
        self.surface = not self.stream_times["volume"]
        self.view = tk.StringVar(value="3D" if not self.surface else "Map")
        self.level = tk.StringVar(
            value="Surface" if self.surface else f"{self.altitude_m:g}"
        )
        self.field = tk.StringVar(value="Temperature")
        self.direction = tk.StringVar(value="East–west")
        self.index = tk.DoubleVar(value=0)
        self.time_label = tk.StringVar()
        self.status = tk.StringVar()
        self.point_label = tk.StringVar()
        self.readout = tk.StringVar()
        self.times = ()
        self.map_plot = None
        self.axis = None
        self.draw_timer = None
        self.play_timer = None
        self.camera = None

        self.build_controls()
        self.change_view(seconds=0)

    def build_controls(self):
        header = tk.Frame(self.root, background="#172638", padx=20, pady=14)
        header.pack(fill="x")
        top = tk.Frame(header, background="#172638")
        top.pack(fill="x")
        tk.Label(
            top,
            text=self.run.directory.name,
            font=("TkDefaultFont", 18, "bold"),
            background="#172638",
            foreground="#f2f7fc",
        ).pack(side="left")
        ttk.Button(top, text="Open forecast", command=self.open).pack(side="right")
        ttk.Button(top, text="Save image", command=self.save_image).pack(
            side="right", padx=8
        )
        config = self.run.metadata["config"]
        detail = (
            f"{config['width_km']:g} × {config['width_km']:g} km    "
            f"{config['spacing_km']:g} km grid    {config['levels']} layers    "
            f"{self.run.metadata['status'].capitalize()}"
        )
        tk.Label(header, text=detail, background="#172638", foreground="#bdccdb").pack(
            anchor="w"
        )

        controls = ttk.Frame(self.root, padding=(16, 10))
        controls.pack(fill="x")
        for mode in ("Map", "Cross-section", "3D"):
            button = ttk.Radiobutton(
                controls,
                text=mode,
                variable=self.view,
                value=mode,
                style="Toolbutton",
                command=self.change_view,
            )
            button.pack(side="left", padx=(0, 4))
            if mode != "Map" and not self.stream_times["volume"]:
                button.state(["disabled"])

        ttk.Label(controls, text="Field").pack(side="left", padx=(18, 5))
        self.field_box = ttk.Combobox(
            controls, textvariable=self.field, state="readonly", width=23
        )
        self.field_box.pack(side="left")
        self.field_box.bind("<<ComboboxSelected>>", self.schedule_draw)
        ttk.Label(controls, text="Altitude (m MSL)").pack(side="left", padx=(16, 5))
        self.level_box = ttk.Combobox(controls, textvariable=self.level, width=11)
        self.level_box.pack(side="left")
        self.level_box.bind("<<ComboboxSelected>>", self.change_level)
        self.level_box.bind("<Return>", self.change_level)

        body = ttk.Frame(self.root, padding=(16, 0, 16, 8))
        body.pack(fill="both", expand=True)
        sidebar = ttk.Frame(body, padding=(12, 14), width=190)
        sidebar.pack(side="right", fill="y")
        sidebar.pack_propagate(False)

        ttk.Label(
            sidebar, text="Selected column", font=("TkDefaultFont", 11, "bold")
        ).pack(anchor="w")
        ttk.Label(sidebar, textvariable=self.point_label, justify="left").pack(
            anchor="w", pady=(5, 14)
        )
        ttk.Label(
            sidebar, textvariable=self.readout, justify="left", wraplength=166
        ).pack(anchor="w")
        self.profile_button = ttk.Button(
            sidebar, text="Point profile", command=self.profile
        )
        self.profile_button.pack(fill="x", pady=(9, 18))
        ttk.Separator(sidebar).pack(fill="x", pady=(0, 12))
        ttk.Label(sidebar, text="Section direction").pack(anchor="w")
        self.direction_box = ttk.Combobox(
            sidebar,
            textvariable=self.direction,
            values=("East–west", "North–south"),
            state="readonly",
            width=14,
        )
        self.direction_box.pack(fill="x", pady=(5, 14))
        self.direction_box.bind("<<ComboboxSelected>>", self.schedule_draw)
        self.hint = ttk.Label(
            sidebar, wraplength=164, justify="left", foreground="#526579"
        )
        self.hint.pack(anchor="w", fill="x")

        plot_frame = ttk.Frame(body)
        plot_frame.pack(side="left", fill="both", expand=True)
        self.figure = Figure(figsize=(8, 6), facecolor="#ffffff", layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        self.canvas.mpl_connect("button_press_event", self.click)

        timeline = ttk.Frame(self.root, padding=(16, 3, 16, 12))
        timeline.pack(fill="x")
        self.play_button = ttk.Button(
            timeline, text="Play", width=7, command=self.toggle_play
        )
        self.play_button.pack(side="left")
        self.slider = ttk.Scale(
            timeline, variable=self.index, command=self.schedule_draw
        )
        self.slider.pack(side="left", fill="x", expand=True, padx=10)
        ttk.Label(timeline, textvariable=self.time_label, width=15, anchor="e").pack(
            side="right"
        )
        ttk.Label(self.root, textvariable=self.status, padding=(16, 0, 16, 8)).pack(
            anchor="w"
        )

    def selection(self):
        if not self.times:
            return 0
        return self.times[min(round(self.index.get()), len(self.times) - 1)]

    def change_view(self, seconds=None):
        self.pause()
        if seconds is None:
            seconds = self.selection()
        mode = self.view.get()
        if mode != "Map":
            self.surface = False
        elif not self.stream_times["volume"]:
            self.surface = True
        self.level.set("Surface" if self.surface else f"{self.altitude_m:g}")
        heights = tuple(str(z) for z in (500, 1000, 2000, 3000, 5000, 10000))
        self.level_box.configure(
            values=("Surface", *heights) if mode == "Map" else heights
        )
        self.level_box.configure(
            state="normal" if self.stream_times["volume"] else "disabled"
        )
        self.direction_box.configure(state="disabled" if mode == "Map" else "readonly")
        self.hint.configure(
            text={
                "Map": "Click the map to select a column.",
                "Cross-section": "Click the section to move along it. The dotted line marks the selected altitude.",
                "3D": "Drag to rotate. Switch to Map to move the section to another column.",
            }[mode]
        )

        self.stream = "surface" if self.surface else "volume"
        fields = self.stream_fields[self.stream]
        self.field_box.configure(
            values=tuple(fields), state="readonly" if fields else "disabled"
        )
        if self.field.get() not in fields:
            self.field.set(
                "Temperature" if "Temperature" in fields else next(iter(fields), "")
            )
        self.times = self.stream_times[self.stream]
        self.slider.configure(from_=0, to=max(1, len(self.times) - 1))
        self.slider.state(["!disabled"] if len(self.times) > 1 else ["disabled"])
        self.play_button.state(["!disabled"] if len(self.times) > 1 else ["disabled"])
        closest = (
            min(range(len(self.times)), key=lambda i: abs(self.times[i] - seconds))
            if self.times
            else 0
        )
        self.index.set(closest)
        self.schedule_draw()

    def change_level(self, _event=None):
        previous = self.surface
        value = self.level.get().strip()
        try:
            if value.lower() == "surface" and self.view.get() == "Map":
                if not self.stream_times["surface"]:
                    raise ValueError("This forecast has no saved surface frames.")
                self.surface = True
            else:
                height = float(value)
                top = self.run.metadata["config"]["top_m"]
                if not np.isfinite(height) or not 0 <= height <= top:
                    raise ValueError(f"Enter an altitude between 0 and {top:g} m MSL.")
                self.surface = False
                self.altitude_m = height
        except ValueError as exc:
            self.level.set("Surface" if self.surface else f"{self.altitude_m:g}")
            self.status.set(str(exc))
            return
        if previous != self.surface:
            self.change_view()
        else:
            self.schedule_draw()

    def schedule_draw(self, _event=None):
        if self.draw_timer is not None:
            self.root.after_cancel(self.draw_timer)
        self.draw_timer = self.root.after(55, self.redraw)

    def redraw(self):
        self.draw_timer = None
        mode = self.view.get()
        if self.axis is not None and getattr(self.axis, "name", "") == "3d":
            self.camera = self.axis.elev, self.axis.azim, self.axis.roll

        seconds = self.selection()
        x, y = self.run.terrain["x"][self.column], self.run.terrain["y"][self.row]
        elevation = self.run.terrain["elevation_m"][self.row, self.column]
        self.point_label.set(f"x  {x:.4f}\ny  {y:.4f}\nTerrain  {elevation:.0f} m MSL")
        self.time_label.set(
            f"{seconds / 3600:.2f} h" if self.times else "No saved frames"
        )
        self.profile_button.state(
            ["!disabled"] if self.stream_times["volume"] else ["disabled"]
        )
        self.readout.set("")
        self.status.set("")
        if not self.times:
            self.clear_plot("No completed snapshots for this view.")
            return

        field = self.stream_fields[self.stream][self.field.get()]
        altitude = None if self.surface else self.altitude_m
        east_west = self.direction.get() == "East–west"
        try:
            if mode == "Map":
                values, units = map_values(self.run, seconds, field, altitude)
                if self.map_plot is None:
                    self.figure.clear()
                    self.map_plot = MapPlot(self.run, self.figure)
                    self.toolbar.update()
                self.axis = self.map_plot.update(
                    field, values, units, seconds, altitude, (x, y)
                )
                self.show_value(values[self.row, self.column], units)
            else:
                self.figure.clear()
                self.map_plot = None
                if mode == "3D":
                    self.axis = draw_volume(
                        self.run,
                        self.figure,
                        seconds,
                        field,
                        altitude,
                        self.row,
                        self.column,
                        east_west,
                        self.camera,
                    )
                else:
                    self.axis = draw_section(
                        self.run,
                        self.figure,
                        seconds,
                        field,
                        altitude,
                        self.row,
                        self.column,
                        east_west,
                    )
                self.toolbar.update()
        except KeyError:
            self.clear_plot(f"{field_name(field)} is unavailable at this saved time.")
            return
        except (OSError, ValueError, RuntimeError) as exc:
            self.clear_plot(str(exc))
            return
        self.status.set(
            f"Saved frame {round(self.index.get()) + 1} of {len(self.times)}  ·  {seconds:g} s"
        )
        self.canvas.draw_idle()

    def show_value(self, value, units):
        if np.ma.is_masked(value):
            self.readout.set("Selected altitude is outside the column.")
        else:
            self.readout.set(f"{self.field.get()}\n{value:.3g} {units}")

    def clear_plot(self, text):
        self.figure.clear()
        self.axis = None
        self.map_plot = None
        self.figure.text(0.5, 0.5, text, ha="center", va="center", wrap=True)
        self.status.set(text)
        self.canvas.draw_idle()

    def click(self, event):
        if event.inaxes is not self.axis or self.toolbar.mode or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return
        mode = self.view.get()
        if mode == "Map":
            try:
                self.run.grid_at(event.xdata, event.ydata)
            except ValueError:
                return
            self.column = int(np.abs(self.run.terrain["x"] - event.xdata).argmin())
            self.row = int(np.abs(self.run.terrain["y"] - event.ydata).argmin())
        elif mode == "Cross-section":
            if self.direction.get() == "East–west":
                self.column = int(
                    np.abs(distance_km(self.run, "x") - event.xdata).argmin()
                )
            else:
                self.row = int(
                    np.abs(distance_km(self.run, "y") - event.xdata).argmin()
                )
        else:
            return
        self.schedule_draw()

    def toggle_play(self):
        if self.play_timer is not None:
            self.pause()
        elif len(self.times) > 1:
            self.play_button.configure(text="Pause")
            self.advance()

    def advance(self):
        self.index.set((round(self.index.get()) + 1) % len(self.times))
        self.schedule_draw()
        self.play_timer = self.root.after(420, self.advance)

    def pause(self):
        if self.play_timer is not None:
            self.root.after_cancel(self.play_timer)
            self.play_timer = None
        self.play_button.configure(text="Play")

    def profile(self):
        x, y = self.run.terrain["x"][self.column], self.run.terrain["y"][self.row]
        seconds = min(
            self.stream_times["volume"], key=lambda t: abs(t - self.selection())
        )
        try:
            column = self.run.profile(x, y, seconds)
        except (OSError, ValueError, RuntimeError) as exc:
            self.status.set(str(exc))
            return
        groups = [
            (title, tuple(key for key in keys if key in column))
            for title, keys in (
                ("Temperature", ("temperature",)),
                ("Relative humidity", ("relative_humidity",)),
                ("Wind components", ("u", "v", "w")),
            )
        ]
        groups = [(title, keys) for title, keys in groups if keys]
        if not groups:
            self.status.set("No temperature, humidity, or wind profiles in this frame.")
            return
        window = tk.Toplevel(self.root)
        window.title(f"Column at {x:.4f}, {y:.4f} · {seconds / 3600:.2f} h")
        fig = Figure(figsize=(10, 5), layout="constrained")
        height = column["height_msl"] / 1000
        axes = fig.subplots(1, len(groups), sharey=True, squeeze=False)[0]
        for axis, (title, keys) in zip(axes, groups):
            for key in keys:
                values, units = display_values(key, column[key])
                axis.plot(values, height, label=field_name(key))
            axis.set(title=title, xlabel=units)
            if len(keys) > 1:
                axis.legend(loc="best", fontsize="small")
            axis.grid(alpha=0.25)
        axes[0].set_ylabel("Height (km MSL)")
        canvas = FigureCanvasTkAgg(fig, master=window)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(canvas, window)
        canvas.draw_idle()

    def open(self):
        directory = filedialog.askdirectory(
            parent=self.root,
            initialdir=self.run.directory.parent,
            title="Open a saved 3D forecast",
        )
        if directory:
            try:
                launch(directory, parent=self.root)
            except (OSError, ValueError, KeyError) as exc:
                messagebox.showerror("Cannot open forecast", str(exc), parent=self.root)

    def save_image(self):
        if self.axis is None:
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".png",
            filetypes=(("PNG image", "*.png"),),
        )
        if path:
            try:
                self.figure.savefig(path, dpi=160)
            except OSError as exc:
                messagebox.showerror("Cannot save image", str(exc), parent=self.root)

    def close(self):
        self.pause()
        if self.draw_timer is not None:
            self.root.after_cancel(self.draw_timer)
        self.root.destroy()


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
