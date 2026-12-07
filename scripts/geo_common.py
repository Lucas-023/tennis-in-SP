"""Shared geography helpers: CRS, municipality boundary, test areas, tile grid.

Everything is computed in SIRGAS 2000 / UTM 23S (EPSG:31983), the native CRS of
the São Paulo orthophotos, so distances and areas are in metres.
"""

import json
from pathlib import Path

import numpy as np
import requests
import shapely
from pyproj import Transformer
from shapely.geometry import box, shape

EPSG = 31983
USER_AGENT = "tennis-court-survey/1.0 (research)"
BOUNDARY_CACHE = Path("data/boundary/sao_paulo_ibge.geojson")
IBGE_URL = ("https://servicodados.ibge.gov.br/api/v3/malhas/municipios/3550308"
            "?formato=application/vnd.geo%2Bjson&qualidade=maxima")

# Small test areas (lon_min, lat_min, lon_max, lat_max), approximate.
TEST_AREAS = {
    "jardim_europa": (-46.6950, -23.5900, -46.6750, -23.5700),
    "morumbi": (-46.7300, -23.6100, -46.7050, -23.5850),
    # Urban/rural transition in the far south (Parelheiros), for the plan step.
    "parelheiros": (-46.7400, -23.8500, -46.7000, -23.8100),
}

_TO_UTM = Transformer.from_crs(4326, EPSG, always_xy=True)


def to_utm(geom_wgs84):
    """Reproject a shapely geometry from WGS84 lon/lat to EPSG:31983."""
    return shapely.transform(
        geom_wgs84, lambda c: np.column_stack(_TO_UTM.transform(c[:, 0], c[:, 1])))


def load_boundary(cache: Path = BOUNDARY_CACHE):
    """Official municipality polygon (IBGE) in EPSG:31983, cached on disk."""
    if not cache.exists():
        r = requests.get(IBGE_URL, timeout=60, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(r.text)
    return to_utm(shape(json.loads(cache.read_text())["features"][0]["geometry"]))


def area_of_interest(area: str | None = None, bbox: str | None = None):
    """Test area, explicit lon/lat bbox, or (default) the whole municipality.

    Test areas are clipped to the municipality, like the full run.
    """
    if area:
        lon0, lat0, lon1, lat1 = TEST_AREAS[area]
    elif bbox:
        lon0, lat0, lon1, lat1 = map(float, bbox.split(","))
    else:
        return load_boundary()
    return to_utm(box(lon0, lat0, lon1, lat1)).intersection(load_boundary())


def build_grid(aoi, tile_m: float, overlap_m: float):
    """Square tiles of side tile_m, stride tile_m - overlap_m, touching the AOI.

    Overlap must exceed the largest object we want to see whole (a court's
    playing area diagonal is ~26 m), so every court is fully inside >=1 tile.
    Tiles are snapped to a global grid anchored at (0, 0), so a tile has the same
    id in a test run and in the full run.

    Each tile also has a *core*: its lower-left stride x stride square. Cores
    partition the plane, so counting an object only in the tile whose core holds
    its centre counts it exactly once despite the overlap.

    Returns a list of dicts with id, grid indices, tile bbox and core bbox.
    """
    stride = tile_m - overlap_m
    xmin, ymin, xmax, ymax = aoi.bounds
    i0, i1 = int(xmin // stride) - 1, int(xmax // stride) + 1
    j0, j1 = int(ymin // stride) - 1, int(ymax // stride) + 1
    tiles = []
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            x, y = round(i * stride, 2), round(j * stride, 2)
            x1, y1 = round(x + tile_m, 2), round(y + tile_m, 2)
            if box(x, y, x1, y1).intersects(aoi):
                tiles.append({
                    "tile_id": f"{i}_{j}", "i": i, "j": j,
                    "xmin": x, "ymin": y, "xmax": x1, "ymax": y1,
                    "core_xmax": round(x + stride, 2),
                    "core_ymax": round(y + stride, 2),
                })
    return tiles
