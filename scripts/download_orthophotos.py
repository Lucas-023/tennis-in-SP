"""Download São Paulo orthophotos (GeoSampa WMS) as georeferenced tiles.

Pipeline:
  1. Tiles come from the plan made by build_tile_plan.py (--plan; by default the
     statuses "urban", "rural_sample" and "rural_empty_sample"), or, without a
     plan, from the plain grid over the municipality / a test area.
  2. Each tile is requested with WMS GetMap and saved as JPEG + world file
     (.jgw) + .prj, so GIS tools and our pipeline can map pixels to coordinates.
  3. Every tile is recorded in manifest.csv (also on interruption).

Built for long unattended runs on an unreliable connection:
  - Resume: tiles already on disk are skipped; a tile is written to a temporary
    file and renamed only when complete, so a crash never leaves half a tile.
  - Internet drops: network errors (no connection, timeout) do not use up the
    retry budget. The worker waits (up to 60 s between attempts) and keeps
    trying until the connection is back, logging that it is waiting.
  - Server overload (HTTP 429/502/503/504) is treated like a network drop:
    the worker backs off (up to 2 min) and waits for the server to recover.
  - Other server errors (bad answer, XML error instead of JPEG) are retried
    --retries times; tiles still failing get up to --passes extra passes at the
    end. Anything left is listed in manifest.csv and retried by re-running.
  - Long answers get cut by unstable connections, so tiles larger than
    --piece-px are fetched as a grid of smaller requests and stitched.
  - Ctrl+C stops cleanly: pending tiles are cancelled, the manifest is written,
    and the same command later continues from where it stopped.

Examples:
  python3 scripts/download_orthophotos.py --plan data/tile_plan/tiles.csv --year 2017
  python3 scripts/download_orthophotos.py --plan data/tile_plan/tiles.csv --year 2020 \
      --only-set audit                                # 2020 imagery of the audit tiles
  python3 scripts/download_orthophotos.py --area jardim_europa      # quick test
  python3 scripts/download_orthophotos.py --dry-run                 # count tiles
"""

import argparse
import csv
import io
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image
from pyproj import CRS

from geo_common import EPSG, TEST_AREAS, USER_AGENT, area_of_interest, build_grid

WMS_URL = "https://raster.geosampa.prefeitura.sp.gov.br/geoserver/geoportal/wms"
# Orthophoto layers on the GeoSampa raster WMS. 2020 is the most recent but the
# server renders it slowly (~7.5 s/tile with 6 workers); 2017 renders ~4x faster
# (~2 s/tile with 8 workers) at similar visual quality.
LAYERS = {"2020": "ORTO_RGB_2020", "2017": "Orto_PMD_RGB_2017"}
DEFAULT_INCLUDE = "urban,rural_sample,rural_empty_sample"
# HTTP codes meaning "server busy or temporarily down": wait, do not give up.
OVERLOADED = {429, 502, 503, 504}

log = logging.getLogger("download")
stop = threading.Event()        # set on Ctrl+C: workers give up waiting
_local = threading.local()      # one HTTP session per worker thread


def session() -> requests.Session:
    """One HTTP session per worker thread (connection reuse, thread-safe)."""
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = USER_AGENT
    return _local.s


def tiles_from_plan(plan: Path, include: set[str], tile_m: float, only: set[str] | None = None):
    """(tile_id, xmin, ymin, xmax, ymax) of the plan tiles to download: those
    whose status is in `include`, or exactly the ids in `only`. Refuses a
    --res x --tile-px that does not match the plan's tile size."""
    with open(plan) as f:
        rows = [r for r in csv.DictReader(f)
                if (r["tile_id"] in only if only is not None else r["status"] in include)]
    tiles = [(r["tile_id"], float(r["xmin"]), float(r["ymin"]),
              float(r["xmax"]), float(r["ymax"])) for r in rows]
    for t in tiles[:1]:
        if abs((t[3] - t[1]) - tile_m) > 0.01:
            raise SystemExit(f"plan tiles are {t[3] - t[1]} m but --res x --tile-px "
                             f"= {tile_m} m; use the same values as the plan")
    return tiles


def write_georef(jpg: Path, x0: float, y1: float, res: float, prj_wkt: str):
    """Write the .jgw world file and .prj next to the JPEG, so each pixel maps
    to UTM and the tile opens georeferenced in QGIS."""
    # World file: pixel size, rotations, and centre of the upper-left pixel.
    jpg.with_suffix(".jgw").write_text(
        f"{res}\n0\n0\n{-res}\n{x0 + res / 2}\n{y1 - res / 2}\n")
    jpg.with_suffix(".prj").write_text(prj_wkt)


def get_jpeg(params: dict, tid: str, retries: int):
    """One WMS GetMap with the retry policy; returns JPEG bytes, "failed" or "pending"."""
    server_errors, net_errors = 0, 0
    while not stop.is_set():
        try:
            r = session().get(WMS_URL, params=params, timeout=(30, 300))
            # GeoServer reports errors as XML with HTTP 200, so check the bytes.
            if r.status_code == 200 and r.content[:3] == b"\xff\xd8\xff":
                if net_errors:
                    log.info("tile %s: connection is back", tid)
                return r.content
            if r.status_code in OVERLOADED:
                # Server busy / gateway down: like a network drop, wait it out
                # without using up the retry budget, backing off up to 2 min.
                net_errors += 1
                wait = min(120, 10 * net_errors)
                if net_errors == 1 or net_errors % 10 == 0:
                    log.warning("tile %s: server overloaded (HTTP %d); waiting, "
                                "retry in %ds", tid, r.status_code, wait)
                stop.wait(wait)
                continue
            server_errors += 1
            msg = f"HTTP {r.status_code}: {r.content[:120]!r}"
            if server_errors >= retries:
                log.warning("tile %s failed %d times (%s); left for a later pass",
                            tid, server_errors, msg)
                return "failed"
            wait = 2 ** server_errors
            log.warning("tile %s server error %d/%d (%s); retry in %ds",
                        tid, server_errors, retries, msg, wait)
        except (requests.ConnectionError, requests.Timeout) as e:
            # No internet / server unreachable: wait as long as it takes.
            net_errors += 1
            wait = min(60, 5 * net_errors)
            if net_errors == 1 or net_errors % 10 == 0:
                log.warning("tile %s: network error (%s); waiting for the "
                            "connection, retry in %ds", tid, type(e).__name__, wait)
        except requests.RequestException as e:
            # ChunkedEncodingError = the answer was cut in the middle (unstable
            # connection / VPN): transient, so it gets a 4x larger retry budget.
            server_errors += 1
            budget = retries * 4 if isinstance(e, requests.exceptions.ChunkedEncodingError) else retries
            wait = min(60, 2 ** server_errors)
            if server_errors >= budget:
                log.warning("tile %s failed: %r", tid, e)
                return "failed"
        stop.wait(wait)
    return "pending"


def fetch_tile(tile, out_dir: Path, layer: str, px: int, res: float,
               prj_wkt: str, retries: int, pause: float, piece_px: int):
    """Download one tile (skipped if already on disk) and write it atomically:
    the .jpg appears only when complete, so an interrupted run never leaves a
    corrupt tile. Returns (tile_id, 'ok' | 'failed' | 'pending', bytes)."""
    tid, x0, y0, x1, y1 = tile
    jpg = out_dir / f"{tid}.jpg"
    if jpg.exists() and jpg.stat().st_size > 0:
        if not jpg.with_suffix(".jgw").exists():
            write_georef(jpg, x0, y1, res, prj_wkt)
        return tid, "ok", jpg.stat().st_size
    # Large tiles are requested as a k x k grid of smaller pieces and stitched:
    # long answers (3072 px at 10 cm, 1-2 min each) were being cut mid-transfer
    # by the connection, while short ones finish before that happens. The
    # stitched image is pixel-identical in georeference to a single request.
    k = max(1, -(-px // piece_px))
    if px % k:
        raise SystemExit(f"--tile-px {px} is not divisible into {k} pieces")
    sub_px, sub_m = px // k, (x1 - x0) / k
    canvas = Image.new("RGB", (px, px)) if k > 1 else None
    data = b""
    for row in range(k):              # row 0 = top (north)
        for col in range(k):
            bx0, by1 = x0 + col * sub_m, y1 - row * sub_m
            params = {
                "service": "WMS", "version": "1.1.1", "request": "GetMap",
                "layers": layer, "styles": "", "srs": f"EPSG:{EPSG}",
                "bbox": f"{bx0},{by1 - sub_m},{bx0 + sub_m},{by1}",
                "width": sub_px, "height": sub_px, "format": "image/jpeg",
            }
            data = get_jpeg(params, tid, retries)
            if isinstance(data, str):
                return tid, data, 0       # "failed" or "pending"
            if canvas is not None:
                canvas.paste(Image.open(io.BytesIO(data)).convert("RGB"),
                             (col * sub_px, row * sub_px))
    if canvas is not None:
        buf = io.BytesIO()
        canvas.save(buf, "JPEG", quality=95)
        data = buf.getvalue()
    write_georef(jpg, x0, y1, res, prj_wkt)
    tmp = jpg.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(jpg)  # atomic: the .jpg exists only when complete
    time.sleep(pause)
    return tid, "ok", len(data)


def run_pass(tiles, args, tile_dir, layer, prj_wkt, results, label):
    """Download `tiles` with a thread pool, logging progress and ETA; on Ctrl+C
    finish the requests in flight and stop cleanly. Status goes into results."""
    t0, n_new = time.time(), 0
    pool = ThreadPoolExecutor(max_workers=args.workers)
    futures = [pool.submit(fetch_tile, t, tile_dir, layer, args.tile_px, args.res,
                           prj_wkt, args.retries, args.pause, args.piece_px)
               for t in tiles]
    try:
        for n, fut in enumerate(as_completed(futures), 1):
            tid, status, size = fut.result()
            results[tid] = (status, size)
            if n % 20 == 0 or n == len(tiles):
                rate = n / (time.time() - t0)
                log.info("%s: %d/%d tiles (%.2f tiles/s, ETA %.0f min)", label, n,
                         len(tiles), rate, (len(tiles) - n) / rate / 60)
    except KeyboardInterrupt:
        log.warning("Ctrl+C: stopping (finishing in-flight requests)...")
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown()


def write_manifest(path: Path, tiles, results, res):
    """manifest.csv: one row per planned tile with bbox, resolution and status."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile_id", "xmin", "ymin", "xmax", "ymax", "epsg", "res_m",
                    "status", "bytes"])
        for tid, x0, y0, x1, y1 in tiles:
            w.writerow([tid, x0, y0, x1, y1, EPSG, res, *results.get(tid, ("pending", 0))])


def main():
    """Select the tiles (plan, --only-set or --only-uncertain), download them
    with a thread pool, retry failed tiles in extra passes, and write
    manifest.csv and config.json. Safe to stop and re-run at any time."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--year", choices=sorted(LAYERS), default="2020",
                   help="orthophoto survey year")
    p.add_argument("--out", help="default: data/orthophotos_<year>")
    p.add_argument("--res", type=float, default=0.3, help="metres per pixel")
    p.add_argument("--tile-px", type=int, default=1024)
    p.add_argument("--piece-px", type=int, default=1024,
                   help="tiles larger than this are fetched as a grid of pieces "
                   "and stitched (short requests survive an unstable connection)")
    p.add_argument("--overlap-m", type=float, default=40.0)
    p.add_argument("--plan", help="tiles.csv from build_tile_plan.py")
    p.add_argument("--include", default=DEFAULT_INCLUDE,
                   help="comma-separated plan statuses to download")
    p.add_argument("--only-set", help="download only the tiles of this annotation set "
                   "or comma list (e.g. audit or dev,train), read from --sets; overrides --include")
    p.add_argument("--sets", default="data/annotation/sets.csv")
    p.add_argument("--only-uncertain", action="store_true",
                   help="with --only-set: keep only tiles already annotated whose "
                   "labels have an uncertain court (class 2), i.e. the ones that "
                   "still need the 2020 image to be decided")
    p.add_argument("--area", choices=sorted(TEST_AREAS), help="small test area")
    p.add_argument("--bbox", help="lon_min,lat_min,lon_max,lat_max (WGS84)")
    p.add_argument("--workers", type=int, default=6,
                   help="parallel requests; keep modest, it is a public server")
    p.add_argument("--pause", type=float, default=0.2, help="seconds after each tile")
    p.add_argument("--retries", type=int, default=5,
                   help="server-error retries per tile (network drops are unlimited)")
    p.add_argument("--passes", type=int, default=3,
                   help="extra passes over tiles that failed")
    p.add_argument("--limit", type=int, help="download at most N tiles")
    p.add_argument("--dry-run", action="store_true", help="only list the tiles")
    args = p.parse_args()

    layer = LAYERS[args.year]
    out_root = Path(args.out or f"data/orthophotos_{args.year}")
    tile_dir = out_root / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(out_root / "download.log")])

    tile_m = args.res * args.tile_px
    if args.plan:
        only = None
        if args.only_set:
            with open(args.sets) as f:
                only = {r["tile_id"] for r in csv.DictReader(f)
                        if r["set"] in args.only_set.split(",")}
        if args.only_uncertain:
            if not only:
                raise SystemExit("--only-uncertain needs --only-set")
            keep = set()
            for name in args.only_set.split(","):
                for f in Path("data/annotation", name, "labels").glob("*.txt"):
                    if any(l.split()[:1] == ["2"] for l in f.read_text().splitlines()):
                        keep.add(f.stem)
            only &= keep
        tiles = tiles_from_plan(Path(args.plan), set(args.include.split(",")), tile_m, only)
        source = f"plan {args.plan} ({'set ' + args.only_set + (' uncertain only' if args.only_uncertain else '') if only is not None else args.include})"
    else:
        aoi = area_of_interest(args.area, args.bbox)
        tiles = [(t["tile_id"], t["xmin"], t["ymin"], t["xmax"], t["ymax"])
                 for t in build_grid(aoi, tile_m, args.overlap_m)]
        source = f"grid over {args.area or args.bbox or 'municipality'}"
    if args.limit:
        tiles = tiles[:args.limit]
    done_before = sum((tile_dir / f"{t[0]}.jpg").exists() for t in tiles)
    log.info("%s | %s | tile %.1f m (%d px @ %.2f m) | %d tiles, %d already on disk",
             layer, source, tile_m, args.tile_px, args.res, len(tiles), done_before)

    (out_root / "config.json").write_text(json.dumps(
        {**vars(args), "layer": layer, "wms": WMS_URL, "epsg": EPSG,
         "tile_m": tile_m, "n_tiles": len(tiles)}, indent=2))
    if args.dry_run:
        return

    prj_wkt = CRS.from_epsg(EPSG).to_wkt(version="WKT1_ESRI")
    results = {}
    try:
        run_pass(tiles, args, tile_dir, layer, prj_wkt, results, "pass 1")
        for k in range(args.passes):
            failed = [t for t in tiles if results.get(t[0], ("pending",))[0] != "ok"]
            if not failed:
                break
            log.info("retrying %d failed tiles (extra pass %d/%d) in 60 s",
                     len(failed), k + 1, args.passes)
            time.sleep(60)
            run_pass(failed, args, tile_dir, layer, prj_wkt, results, f"retry {k + 1}")
    except KeyboardInterrupt:
        log.warning("interrupted; run the same command again to continue")
    finally:
        write_manifest(out_root / "manifest.csv", tiles, results, args.res)
        counts = {}
        for t in tiles:
            s = results.get(t[0], ("pending",))[0]
            counts[s] = counts.get(s, 0) + 1
        log.info("status: %s (manifest.csv written)", counts)
        if counts.get("ok", 0) < len(tiles):
            log.warning("%d tiles not downloaded yet; run the same command again",
                        len(tiles) - counts.get("ok", 0))


if __name__ == "__main__":
    main()
