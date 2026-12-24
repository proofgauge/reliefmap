"""reliefmap: procedural shaded-relief topographic maps with Swiss hillshading and contours."""

from reliefmap.export import MapScene, render_still, render_to_file
from reliefmap.presets import PRESET_NAMES, PRESETS, ReliefPreset, get_preset
from reliefmap.render import RenderOptions, generate_dem, load_dem, render_image, render_map

__version__ = "1.0.0"

__all__ = [
    "PRESETS",
    "PRESET_NAMES",
    "MapScene",
    "ReliefPreset",
    "RenderOptions",
    "__version__",
    "generate_dem",
    "get_preset",
    "load_dem",
    "render_image",
    "render_map",
    "render_still",
    "render_to_file",
]
