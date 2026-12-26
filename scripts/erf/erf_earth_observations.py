"""Read DWD radar and NOAA soundings for the regional ERF calibration."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

RADAR = "https://opendata.dwd.de/climate_environment/CDC/grids_germany/hourly/radolan/recent/bin/"
RADAR_FORMAT = "https://opendata.dwd.de/climate_environment/CDC/help/RADOLAN/Unterstuetzungsdokumente/Unterstuetzungsdokument_fuer_Programmierer-Lesen_des_RADOLAN-Binaerformats.pdf"
IGRA = "https://www.ncei.noaa.gov/pub/data/igra/"
LINDENBERG = "GMM00010393"
SOUNDINGS = f"{LINDENBERG}-data-beg2026.txt.zip"
STATIONS = "igra2-station-list.txt"
# Latitude and longitude are rounded town centres. The hours are UTC and
# identify consecutive RW accumulations ending 50 minutes past the hour.
STORMS = (
    (
        "Ulm",
        "250604",
        (17, 18, 19),
        (48.40, 9.99),
        "https://apnews.com/article/3ac5ddaef654f36dbfca66587a4125ba",
    ),
    (
        "Eschweiler",
        "250702",
        (15, 16, 17),
        (50.82, 6.27),
        "https://www.wettergefahren-fruehwarnung.de/Ereignis/20250706_e.html",
    ),
    (
        "Bruchsal",
        "250724",
        (17, 18, 19),
        (49.12, 8.60),
        "https://www.nonstopnews.de/meldung/47038",
    ),
    (
        "Mammendorf",
        "250904",
        (19, 20, 21),
        (48.21, 11.16),
        "https://www.kreisbote.de/lokales/fuerstenfeldbruck/schweres-unwetter-im-landkreis-fuerstenfeldbruck-sorgt-fuer-chaos-93918972.html",
    ),
    (
        "Fürstenwalde",
        "260819",
        (14, 15, 16),
        (52.36, 14.06),
        "https://apnews.com/article/40f057a1faff2ad0a4428a54f95fa44c",
    ),
)
FAIR_DAYS = tuple(f"2608{day:02d}" for day in range(1, 16))
FAIR_HOURS = tuple(range(6, 12))


def radar_name(day, hour):
    return f"raa01-rw_10000-{day}{hour:02d}50-dwd---bin.gz"


def observation_urls():
    winds = (f"{IGRA}{STATIONS}", f"{IGRA}data/data-y2d/{SOUNDINGS}")
    storm_days = [(day, hours) for _, day, hours, _, _ in STORMS]
    fair_days = [(day, FAIR_HOURS) for day in FAIR_DAYS]
    return winds + tuple(
        RADAR + radar_name(day, hour)
        for day, hours in storm_days + fair_days
        for hour in hours
    )


def download_observations(directory):
    directory.mkdir(parents=True, exist_ok=True)

    def fetch(url):
        destination = directory / url.rsplit("/", 1)[1]
        if destination.is_file():
            return
        with urlopen(url, timeout=45) as source:
            payload = source.read()
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(payload)
        temporary.replace(destination)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, observation_urls()))


def read_rw(path, expected_time):
    raw = gzip.decompress(path.read_bytes())
    header, separator, payload = raw.partition(b"\x03")
    header = header.decode("ascii")
    if not separator or not header.startswith("RW"):
        raise ValueError(f"Expected a binary RADOLAN RW composite in {path.name}")
    timestamp = datetime.strptime(
        header[15:17] + header[13:15] + header[2:8], "%y%m%d%H%M"
    )
    grid = re.search(r"GP\s*(\d+)\s*x\s*(\d+)", header)
    precision = re.search(r"PR\s*E([+-]\d+)\s*INT\s*(\d+)", header)
    if (
        timestamp != expected_time
        or grid is None
        or grid.groups() != ("900", "900")
        or precision is None
        or int(precision[2]) != 60
        or len(payload) != 900 * 900 * 2
    ):
        raise ValueError(
            f"Unexpected time, resolution or product encoding in {path.name}"
        )
    pixels = np.frombuffer(payload, dtype="<u2").reshape(900, 900)
    rain = (pixels & 0x0FFF) * 10.0 ** int(precision[1])
    rain[(pixels & 0xA000) != 0] = np.nan  # nodata and radar clutter
    return rain


def radar_square(directory, day, hours, centre):
    # DWD 900x900 RADOLAN grid, spherical polar stereographic, coordinates in km.
    latitude = np.deg2rad(centre[0])
    longitude = np.deg2rad(centre[1] - 10.0)
    radius = (
        6370.04
        * (1 + np.sin(np.deg2rad(60)))
        * np.cos(latitude)
        / (1 + np.sin(latitude))
    )
    x, y = radius * np.sin(longitude), -radius * np.cos(longitude)
    col, row = round(x + 523.4621669), round(y + 4658.6447243)
    output = []
    for hour in hours:
        time = datetime.strptime(f"{day}{hour:02d}50", "%y%m%d%H%M")
        source = read_rw(directory / radar_name(day, hour), time)
        crop = source[row - 64 : row + 64, col - 64 : col + 64]
        if crop.shape != (128, 128):
            raise ValueError(
                f"Radar square at {centre} extends beyond the national grid"
            )
        # A missing 1 km pixel invalidates the corresponding 4 km mean.
        output.append(crop.reshape(32, 4, 32, 4).mean(axis=(1, 3)))
    return np.array(output)


def lindenberg_station(directory):
    with (directory / STATIONS).open(encoding="ascii") as file:
        record = next(line for line in file if line.startswith(LINDENBERG))
    return float(record[12:20]), float(record[21:30]), float(record[31:37])


def wind_at_height(levels, station_elevation, target_agl=250):
    profile = np.array(levels, dtype=float)
    if not len(profile):
        return None
    surface, pressure, height, direction, speed = profile.T
    height[surface.astype(bool) & (height <= -8000)] = station_elevation
    known = (height > -8000) & (pressure > 0)
    known = np.flatnonzero(known)[np.argsort(height[known])]
    target = station_elevation + target_agl
    if len(known) < 2 or not height[known[0]] <= target <= height[known[-1]]:
        return None
    p = np.interp(target, height[known], np.log(pressure[known]))
    has_direction = (direction >= 0) & (direction <= 360)
    valid = (pressure > 0) & (speed >= 0) & (has_direction | (speed == 0))
    valid = np.flatnonzero(valid)[np.argsort(pressure[valid])]
    logp = np.log(pressure[valid])
    high = np.searchsorted(logp, p)
    if high == 0 or high == len(logp) or 8000 * (logp[high] - logp[high - 1]) > 400:
        return None
    speed = speed[valid] / 10
    direction = np.deg2rad(direction[valid])
    u = np.interp(p, logp, -speed * np.sin(direction))
    v = np.interp(p, logp, -speed * np.cos(direction))
    return float(np.hypot(u, v))


def lindenberg_wind(directory, days, station_elevation):
    dates = {datetime.strptime(day, "%y%m%d").date(): day for day in days}
    blocks = {}
    current = None
    with ZipFile(directory / SOUNDINGS) as zip_file:
        with zip_file.open(f"{LINDENBERG}-data.txt") as records:
            for record in records:
                line = record.decode("ascii")
                if line.startswith("#"):
                    day, hour = line[13:23], line[24:26]
                    current = (
                        dates.get(datetime.strptime(day, "%Y %m %d").date())
                        if hour == "12"
                        else None
                    )
                    if current:
                        levels = []
                        blocks.setdefault(current, []).append(levels)
                elif current:
                    levels.append(
                        (
                            line[1] == "1",
                            int(line[9:15]),
                            int(line[16:21]),
                            int(line[40:45]),
                            int(line[46:51]),
                        )
                    )
    return {
        day: next(
            (
                speed
                for levels in blocks.get(day, ())
                if (speed := wind_at_height(levels, station_elevation)) is not None
            ),
            None,
        )
        for day in days
    }
