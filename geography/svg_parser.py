"""Inspection and selective rasterization of the canonical SVG source."""

from __future__ import annotations

import base64
import io
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
from xml.etree import ElementTree as ET

import cairosvg
import numpy as np
from PIL import Image
from numpy.typing import NDArray

SVG_NS = "http://www.w3.org/2000/svg"
INKSCAPE_NS = "http://www.inkscape.org/namespaces/inkscape"
XLINK_NS = "http://www.w3.org/1999/xlink"
LABEL = f"{{{INKSCAPE_NS}}}label"
HREF = f"{{{XLINK_NS}}}href"


@dataclass(frozen=True)
class SvgGeometry:
    min_x: float
    min_y: float
    width: float
    height: float


class MidgardSvg:
    """Read the structured SVG and render only evidence-bearing layers."""

    def __init__(self, filename: str | Path):
        self.filename = Path(filename)
        self.root = ET.parse(self.filename).getroot()
        values = [float(value) for value in self.root.attrib["viewBox"].split()]
        self.geometry = SvgGeometry(*values)
        self._parent = {
            child: parent for parent in self.root.iter() for child in parent
        }

    def inspect(self) -> dict[str, Any]:
        counts = Counter(_local_name(element.tag) for element in self.root.iter())
        layers = []
        for child in list(self.root):
            if _local_name(child.tag) == "g":
                layers.append(
                    {
                        "id": child.get("id"),
                        "label": child.get(LABEL),
                        "style": child.get("style"),
                        "transform": child.get("transform"),
                        "element_counts": dict(
                            Counter(
                                _local_name(item.tag)
                                for item in child.iter()
                                if item is not child
                            )
                        ),
                    }
                )
        images = [self._image_metadata(element) for element in self.iter_images()]
        return {
            "view_box": {
                "min_x": self.geometry.min_x,
                "min_y": self.geometry.min_y,
                "width": self.geometry.width,
                "height": self.geometry.height,
            },
            "element_counts": dict(counts),
            "layers": layers,
            "images": images,
            "land_mask": {
                "element_id": self._find_labeled("path", "Midgard").get("id"),
                "provenance": "direct vector compound path",
            },
        }

    def iter_images(self) -> Iterator[ET.Element]:
        for element in self.root.iter():
            if _local_name(element.tag) == "image":
                yield element

    def stitched_footprints(self) -> list[dict[str, Any]]:
        footprints = []
        for image in self.iter_images():
            label = image.get(LABEL)
            if label in {"Midgard", "Myrkgard"}:
                continue
            x = float(image.get("x", "0"))
            y = float(image.get("y", "0"))
            width = float(image.get("width", "0"))
            height = float(image.get("height", "0"))
            corners = np.array(
                [
                    [x, y, 1],
                    [x + width, y, 1],
                    [x + width, y + height, 1],
                    [x, y + height, 1],
                ],
                dtype=float,
            )
            matrix = self._effective_transform(image)
            transformed = (matrix @ corners.T).T[:, :2]
            footprints.append(
                {
                    "label": label,
                    "id": image.get("id"),
                    "corners": transformed.tolist(),
                    "embedded": (image.get(HREF) or image.get("href") or "").startswith(
                        "data:"
                    ),
                }
            )
        return footprints

    def render_land_fraction(self, width: int) -> NDArray[np.float32]:
        path = deepcopy(self._find_labeled("path", "Midgard"))
        path.set("style", "fill:#000000;fill-opacity:1;stroke:none;display:inline")
        isolated = self._new_root()
        isolated.append(path)
        rgba = self._render(isolated, width)
        return rgba[..., 3].astype(np.float32) / 255.0

    def render_global_reference(self, width: int) -> NDArray[np.float32]:
        image = self._find_labeled("image", "Midgard")
        isolated = self._new_root()
        chain: list[ET.Element] = []
        current = self._parent.get(image)
        while current is not None and current is not self.root:
            chain.append(current)
            current = self._parent.get(current)
        container = isolated
        for ancestor in reversed(chain):
            group = ET.Element(ancestor.tag)
            if ancestor.get("transform"):
                group.set("transform", ancestor.get("transform", ""))
            container.append(group)
            container = group
        copied = deepcopy(image)
        copied.set("style", "display:inline;opacity:1")
        container.append(copied)
        return self._render(isolated, width).astype(np.float32) / 255.0

    def world_reference_footprint(self):
        """Actual registered global raster corners, including ancestor transforms."""
        element = self._find_labeled("image", "Midgard")
        x, y, w, h = (float(element.get(k, "0")) for k in ("x", "y", "width", "height"))
        points = np.array([[x, y, 1], [x + w, y, 1], [x + w, y + h, 1], [x, y + h, 1]])
        return (self._effective_transform(element) @ points.T).T[:, :2].tolist()

    def _find_labeled(self, tag: str, label: str) -> ET.Element:
        for element in self.root.iter():
            if _local_name(element.tag) == tag and element.get(LABEL) == label:
                return element
        raise ValueError(f"SVG has no {tag!r} labeled {label!r}")

    def _new_root(self) -> ET.Element:
        attributes = {
            "version": self.root.get("version", "1.1"),
            "width": self.root.get("width", str(self.geometry.width)),
            "height": self.root.get("height", str(self.geometry.height)),
            "viewBox": self.root.get("viewBox", ""),
        }
        return ET.Element(f"{{{SVG_NS}}}svg", attributes)

    def _render(self, root: ET.Element, width: int) -> NDArray[np.uint8]:
        height = round(width * self.geometry.height / self.geometry.width)
        output = io.BytesIO()
        cairosvg.svg2png(
            bytestring=ET.tostring(root),
            write_to=output,
            output_width=width,
            output_height=height,
        )
        return np.asarray(Image.open(io.BytesIO(output.getvalue())).convert("RGBA"))

    def _image_metadata(self, image: ET.Element) -> dict[str, Any]:
        href = image.get(HREF) or image.get("href") or ""
        embedded = href.startswith("data:")
        pixel_size: list[int] | None = None
        image_format: str | None = None
        byte_count: int | None = None
        if embedded:
            try:
                payload = base64.b64decode(href.split(",", 1)[1])
                with Image.open(io.BytesIO(payload)) as source:
                    pixel_size = [source.width, source.height]
                    image_format = source.format
                byte_count = len(payload)
            except Exception:
                pass
        parent = self._parent.get(image)
        return {
            "id": image.get("id"),
            "label": image.get(LABEL),
            "parent_layer": None if parent is None else parent.get(LABEL),
            "x": float(image.get("x", "0")),
            "y": float(image.get("y", "0")),
            "width": float(image.get("width", "0")),
            "height": float(image.get("height", "0")),
            "transform": image.get("transform"),
            "style": image.get("style"),
            "embedded": embedded,
            "external_reference": None if embedded else href,
            "pixel_size": pixel_size,
            "format": image_format,
            "byte_count": byte_count,
        }

    def _effective_transform(self, element: ET.Element) -> NDArray[np.float64]:
        chain = []
        current: ET.Element | None = element
        while current is not None and current is not self.root:
            chain.append(_transform_matrix(current.get("transform")))
            current = self._parent.get(current)
        result = np.eye(3)
        for matrix in reversed(chain):
            result = result @ matrix
        return result


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _transform_matrix(transform: str | None) -> NDArray[np.float64]:
    if not transform:
        return np.eye(3)
    result = np.eye(3)
    for name, body in re.findall(r"([A-Za-z]+)\s*\(([^)]*)\)", transform):
        values = [float(item) for item in re.split(r"[\s,]+", body.strip()) if item]
        if name == "translate":
            tx = values[0]
            ty = values[1] if len(values) > 1 else 0.0
            matrix = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=float)
        elif name == "matrix" and len(values) == 6:
            a, b, c, d, e, f = values
            matrix = np.array([[a, c, e], [b, d, f], [0, 0, 1]], dtype=float)
        elif name == "scale":
            sx = values[0]
            sy = values[1] if len(values) > 1 else sx
            matrix = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=float)
        else:
            continue
        result = result @ matrix
    return result
