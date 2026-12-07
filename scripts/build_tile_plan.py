"""Decide which orthophoto tiles to download: exclusion rule + stratified sample.

Methodology (each step is logged and saved as evidence):

  1. Grid: same tile grid as download_orthophotos.py (geo_common.build_grid).

  2. Building flag: a tile is "empty" if the official building footprint layer
     (GeoSampa `edificacao`, ~2.8M footprints) has no building within `buffer`
     metres of it. This flags open water (Billings, Guarapiranga) and continuous
     forest (Cantareira, far south).

     Evidence for the buffer: for every tennis court mapped in OpenStreetMap we
     measure the distance to the nearest building (bbox distance, thresholds
     0/25/50/100/200/500 m) and report how many OSM courts fall in empty tiles.

     Caveat found on the full run: the building layer has holes. 3 of the 640
     OSM courts sit in "empty" tiles that clearly contain buildings on the
     orthophoto (a dense neighbourhood in the north, a farm in the south). So
     "empty" is NOT used to drop tiles; it only defines a low-prior stratum.

  3. Strata, using the Rural Zone of the 2014 Master Plan (PDE, GeoSampa layer
     `pde2014_v_zu_zr_01a_map`, tile centre inside it):
       - urban (any building flag): downloaded and processed in full;
       - rural with buildings: random sample (--rural-sample-frac);
       - rural empty: random sample (--empty-sample-frac).
     Each sampled stratum total is estimated as N/n * (courts counted in the
     sampled tiles' cores), with an upper bound when nothing is found (rule of
     three: 3N/n at 95%). Samples use a fixed seed.

Outputs (in --out): tiles.csv, osm_courts.csv, summary.json, plan_map.png,
plan.log and a cache of building queries (so re-runs are fast and resumable).

Examples:
  python3 scripts/build_tile_plan.py --area parelheiros   # quick test
  python3 scripts/build_tile_plan.py                      # whole city
"""

import argparse
import csv
import json
import logging
import math
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import shapely
from shapely.geometry import Point, box, shape
from shapely.ops import unary_union

from geo_common import EPSG, USER_AGENT, area_of_interest, build_grid, to_utm

WFS_URL = "https://wms.geosampa.prefeitura.sp.gov.br/geoserver/geoportal/wfs"
BUILDINGS = "geoportal:edificacao"
PDE_ZONES = "geoportal:pde2014_v_zu_zr_01a_map"
OVERPASS_URLS = ["https://overpass-api.de/api/interpreter",
                 "https://overpass.kumi.systems/api/interpreter",
                 "https://overpass.private.coffee/api/interpreter"]
OSM_DIST_STEPS = [0, 25, 50, 100, 200, 500]  # metres

log = logging.getLogger("plan")


class BuildingIndex:
    """Answers "is there any building inside this bbox?" via WFS, with a cache.

    Uses GetFeature with count=1: the server stops at the first match, so a
    query costs ~2 s whether the area holds 1 or 50,000 buildings.
    """

    def __init__(self, cache_file: Path, retries: int = 5):
        self.cache_file, self.retries = cache_file, retries
        self.lock = threading.Lock()
        self.cache = {}
        if cache_file.exists():
            for line in cache_file.read_text().splitlines():
                parts = line.rsplit(" ", 1)
                # Skip a line cut short by a crash; it is simply queried again.
                if len(parts) == 2 and parts[1] in ("0", "1") and parts[0].count(",") == 3:
                    self.cache[parts[0]] = parts[1] == "1"
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.n_queries = 0

    def any_in(self, x0, y0, x1, y1) -> bool | None:
        """True/False if the GeoSampa building layer has at least one building
        in the bbox (a WFS query asking for count=1, answered from the cache
        when already asked); None if every retry failed."""
        key = f"{x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}"
        if key in self.cache:
            return self.cache[key]
        params = {"service": "WFS", "version": "2.0.0", "request": "GetFeature",
                  "typeNames": BUILDINGS, "count": 1,
                  "propertyName": "cd_identificador",
                  "outputFormat": "application/json",
                  "bbox": f"{key},urn:ogc:def:crs:EPSG::{EPSG}"}
        for attempt in range(1, self.retries + 1):
            try:
                r = self.session.get(WFS_URL, params=params, timeout=180)
                found = len(r.json()["features"]) > 0
                with self.lock:
                    self.cache[key] = found
                    self.n_queries += 1
                    with open(self.cache_file, "a") as f:
                        f.write(f"{key} {int(found)}\n")
                return found
            except (requests.RequestException, ValueError, KeyError) as e:
                log.warning("building query %s failed (%r), attempt %d", key, e, attempt)
                time.sleep(2 ** attempt)
        return None  # unknown: callers keep the tile (conservative)


def fetch_pde_rural_zone(cache: Path):
    """The Rural Zone of the 2014 Master Plan (PDE) as one polygon in UTM,
    downloaded once from GeoSampa and cached; defines the rural strata."""
    if not cache.exists():
        r = requests.get(WFS_URL, timeout=300, headers={"User-Agent": USER_AGENT},
                         params={"service": "WFS", "version": "2.0.0",
                                 "request": "GetFeature", "typeNames": PDE_ZONES,
                                 "outputFormat": "application/json"})
        r.raise_for_status()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(r.text)
    feats = json.loads(cache.read_text())["features"]
    rural = [shape(f["geometry"]) for f in feats
             if f["properties"]["nm_perimetro_divisao_pde"] == "Zona Rural"]
    zone = unary_union(rural)  # already EPSG:31983
    shapely.prepare(zone)  # fast repeated contains() calls
    return zone


def fetch_osm_courts(cache: Path):
    """OSM tennis courts in the municipality, as (osm_id, polygon/point) in UTM."""
    if not cache.exists():
        q = """[out:json][timeout:180];
area["wikidata"="Q174"]->.sp;
nwr["leisure"="pitch"]["sport"="tennis"](area.sp);
out geom;"""
        # Overpass mirrors sometimes answer HTTP 200 with an HTML error page, so
        # only a parseable JSON with "elements" is accepted and cached.
        for attempt in range(5):
            for url in OVERPASS_URLS:
                try:
                    r = requests.post(url, data={"data": q}, timeout=300,
                                      headers={"User-Agent": USER_AGENT})
                    r.raise_for_status()
                    if "elements" not in r.json():
                        raise ValueError("no elements in response")
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    cache.write_text(r.text)
                    break
                except (requests.RequestException, ValueError) as e:
                    log.warning("Overpass %s failed: %r", url, e)
            else:
                time.sleep(30 * (attempt + 1))
                continue
            break
        else:
            raise RuntimeError("all Overpass endpoints failed")
    courts = []
    for e in json.loads(cache.read_text())["elements"]:
        if e["type"] == "node":
            geom = Point(e["lon"], e["lat"])
        elif e["type"] == "way" and len(e.get("geometry", [])) >= 3:
            geom = box(*shape({"type": "LineString", "coordinates":
                               [(p["lon"], p["lat"]) for p in e["geometry"]]}).bounds)
        elif e["type"] == "relation" and "bounds" in e:
            b = e["bounds"]
            geom = box(b["minlon"], b["minlat"], b["maxlon"], b["maxlat"])
        else:
            continue
        courts.append((f"{e['type']}/{e['id']}", to_utm(geom)))
    return courts


def court_building_distance(index: BuildingIndex, geom):
    """Smallest step d in OSM_DIST_STEPS with a building within d m of the court
    bbox, or None if beyond the last step."""
    x0, y0, x1, y1 = geom.bounds
    for d in OSM_DIST_STEPS:
        found = index.any_in(x0 - d, y0 - d, x1 + d, y1 + d)
        if found is None:
            return "error"
        if found:
            return d
    return None


def classify_tiles(tiles, index: BuildingIndex, buffer_m, block, workers):
    """Exclusion rule, hierarchically: query blocks of block x block tiles first;
    if a whole (buffered) block has no building, all its tiles are flagged empty
    without per-tile queries. Otherwise each tile is queried."""
    blocks = {}
    for t in tiles:
        blocks.setdefault((t["i"] // block, t["j"] // block), []).append(t)

    def bbox_of(ts):
        return (min(t["xmin"] for t in ts) - buffer_m, min(t["ymin"] for t in ts) - buffer_m,
                max(t["xmax"] for t in ts) + buffer_m, max(t["ymax"] for t in ts) + buffer_m)

    keys = list(blocks)
    with ThreadPoolExecutor(workers) as pool:
        block_has = dict(zip(keys, pool.map(lambda k: index.any_in(*bbox_of(blocks[k])), keys)))
    log.info("blocks: %d (%d without any building)", len(keys),
             sum(v is False for v in block_has.values()))

    todo = [t for k, ts in blocks.items() if block_has[k] is not False for t in ts]
    for k, ts in blocks.items():
        if block_has[k] is False:
            for t in ts:
                t["has_building"] = False
    done = [0]

    def per_tile(t):
        t["has_building"] = index.any_in(*bbox_of([t]))
        done[0] += 1
        if done[0] % 500 == 0:
            log.info("per-tile building checks: %d/%d", done[0], len(todo))

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(per_tile, todo))


def plot_plan(tiles, courts, aoi, path: Path):
    """plan_map.png: tiles coloured by stratum / sample status, with OSM courts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    colors = {"urban": "#2a7fff", "rural_sample": "#e8590c",
              "rural_unsampled": "#f5c89a", "rural_empty_sample": "#6b6b6b",
              "rural_empty_unsampled": "#dddddd"}
    fig, ax = plt.subplots(figsize=(9, 12), dpi=120)
    for t in tiles:
        ax.add_patch(Rectangle((t["xmin"], t["ymin"]), t["core_xmax"] - t["xmin"],
                               t["core_ymax"] - t["ymin"], lw=0,
                               color=colors[t["status"]]))
    for g in getattr(aoi, "geoms", [aoi]):
        ax.plot(*g.exterior.xy, color="black", lw=0.6)
    xs = [g.centroid.x for _, g in courts]
    ys = [g.centroid.y for _, g in courts]
    ax.scatter(xs, ys, s=3, color="#c92a2a", label="OSM tennis courts", zorder=3)
    for k, c in colors.items():
        ax.scatter([], [], marker="s", color=c, label=k)
    ax.set_aspect("equal")
    ax.autoscale()
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Tile plan: strata and exclusions")
    ax.set_xlabel(f"EPSG:{EPSG} x (m)")
    ax.set_ylabel("y (m)")
    fig.tight_layout()
    fig.savefig(path)


def main():
    """Grid over the municipality -> building flag per tile (WFS, cached) ->
    strata (PDE rural zone x building flag) and fixed-seed rural samples ->
    OSM court check -> tiles.csv, osm_courts.csv, summary.json, plan_map.png."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/tile_plan")
    p.add_argument("--res", type=float, default=0.3, help="must match the download")
    p.add_argument("--tile-px", type=int, default=1024)
    p.add_argument("--overlap-m", type=float, default=40.0)
    p.add_argument("--area", help="test area name from geo_common.TEST_AREAS")
    p.add_argument("--bbox", help="lon_min,lat_min,lon_max,lat_max (WGS84)")
    p.add_argument("--buffer-m", type=float, default=100.0,
                   help="exclude tiles with no building within this distance")
    p.add_argument("--rural-sample-frac", type=float, default=0.2,
                   help="sample fraction of rural tiles with buildings")
    p.add_argument("--empty-sample-frac", type=float, default=0.1,
                   help="sample fraction of rural tiles without buildings")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--block", type=int, default=8, help="tiles per block side")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(out / "plan.log")])
    t0 = time.time()

    aoi = area_of_interest(args.area, args.bbox)
    tiles = build_grid(aoi, args.res * args.tile_px, args.overlap_m)
    log.info("AOI %.1f km2, %d tiles", aoi.area / 1e6, len(tiles))

    rural_zone = fetch_pde_rural_zone(Path("data/reference/pde2014_urban_rural.geojson"))
    courts = [(cid, g) for cid, g in
              fetch_osm_courts(Path("data/reference/osm_tennis_courts.json"))
              if aoi.contains(g.centroid)]
    log.info("PDE rural zone %.1f km2 | OSM tennis courts in AOI: %d",
             rural_zone.area / 1e6, len(courts))

    index = BuildingIndex(out / "building_queries.cache")

    # Evidence for the buffer: distance from each OSM court to nearest building.
    with ThreadPoolExecutor(args.workers) as pool:
        dists = list(pool.map(lambda c: court_building_distance(index, c[1]), courts))
    dist_hist = Counter("error" if d == "error" else
                        (f">{OSM_DIST_STEPS[-1]}" if d is None else f"<={d}") for d in dists)
    log.info("OSM court -> nearest building distance: %s", dict(sorted(dist_hist.items())))

    # Exclusion rule.
    classify_tiles(tiles, index, args.buffer_m, args.block, args.workers)

    # Strata and sample.
    for t in tiles:
        c = Point((t["xmin"] + t["xmax"]) / 2, (t["ymin"] + t["ymax"]) / 2)
        t["stratum"] = "rural" if rural_zone.contains(c) else "urban"
        # has_building None (query failed) counts as "has buildings".
        t["empty"] = t["has_building"] is False

    def sample(pop, frac):
        # simple random sample of a fraction of a stratum, fixed seed (sorted ids
        # first, so the draw does not depend on the order of the tiles)
        n = min(len(pop), math.ceil(frac * len(pop)))
        ids = sorted(t["tile_id"] for t in pop)
        return set(random.Random(args.seed).sample(ids, n))

    rural_built = [t for t in tiles if t["stratum"] == "rural" and not t["empty"]]
    rural_empty = [t for t in tiles if t["stratum"] == "rural" and t["empty"]]
    sampled = sample(rural_built, args.rural_sample_frac)
    sampled_empty = sample(rural_empty, args.empty_sample_frac)
    for t in tiles:
        if t["stratum"] == "urban":
            t["status"] = "urban"
        elif not t["empty"]:
            t["status"] = "rural_sample" if t["tile_id"] in sampled else "rural_unsampled"
        else:
            t["status"] = ("rural_empty_sample" if t["tile_id"] in sampled_empty
                           else "rural_empty_unsampled")

    # Check of the building flag: where do the OSM courts fall?
    by_core = {}
    for t in tiles:
        by_core[(t["i"], t["j"])] = t
    stride = args.res * args.tile_px - args.overlap_m
    court_rows = []
    for (cid, g), d in zip(courts, dists):
        c = g.centroid
        t = by_core.get((int(c.x // stride), int(c.y // stride)))
        court_rows.append({"osm_id": cid, "x": round(c.x, 1), "y": round(c.y, 1),
                           "nearest_building_m": "error" if d == "error" else
                           (f">{OSM_DIST_STEPS[-1]}" if d is None else d),
                           "core_tile": t["tile_id"] if t else "",
                           "tile_status": t["status"] if t else "outside_grid",
                           "tile_empty_in_building_layer": t["empty"] if t else ""})
    courts_by_status = Counter(r["tile_status"] for r in court_rows)

    # Save.
    fields = ["tile_id", "i", "j", "xmin", "ymin", "xmax", "ymax", "core_xmax",
              "core_ymax", "stratum", "has_building", "status"]
    with open(out / "tiles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(tiles)
    with open(out / "osm_courts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(court_rows[0]) if court_rows else ["osm_id"])
        w.writeheader()
        w.writerows(court_rows)

    status_counts = Counter(t["status"] for t in tiles)
    summary = {
        "params": vars(args),
        "tile_m": args.res * args.tile_px, "core_m": stride,
        "aoi_km2": round(aoi.area / 1e6, 1),
        "tiles_total": len(tiles),
        "tiles_by_status": dict(status_counts),
        "tiles_to_download": sum(status_counts[k] for k in
                                 ("urban", "rural_sample", "rural_empty_sample")),
        "urban_tiles_without_buildings_in_layer": sum(
            t["empty"] for t in tiles if t["stratum"] == "urban"),
        "sampled_strata": {
            name: {"N_tiles": len(pop), "n_sampled": len(ids),
                   "upper_bound_95_if_zero_found":
                       round(3 * len(pop) / len(ids), 1) if ids else None}
            for name, pop, ids in (("rural_built", rural_built, sampled),
                                   ("rural_empty", rural_empty, sampled_empty))
        },
        "osm_courts_in_aoi": len(courts),
        "osm_court_nearest_building": dict(dist_hist),
        "osm_courts_by_tile_status": dict(courts_by_status),
        "building_queries_made": index.n_queries,
        "runtime_s": round(time.time() - t0),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_plan(tiles, courts, aoi, out / "plan_map.png")
    log.info("summary: %s", json.dumps({k: summary[k] for k in
             ("tiles_total", "tiles_by_status", "tiles_to_download", "sampled_strata",
              "osm_courts_by_tile_status")}))
    n_empty = sum(1 for r, (_, g) in zip(court_rows, courts)
                  if by_core.get((int(g.centroid.x // stride),
                                  int(g.centroid.y // stride)), {}).get("empty"))
    if n_empty:
        log.warning("%d OSM courts fall in tiles flagged empty by the building layer "
                    "(layer holes); see osm_courts.csv", n_empty)


if __name__ == "__main__":
    main()
