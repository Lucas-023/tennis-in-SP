"""Maps of the detected courts: a static figure for the report and an
interactive HTML map.

Inputs: detections.geojson and estimate.json written by estimate_count.py (the
detections the estimate counts: score >= threshold, centre in a tile core,
inside the city), and the municipality boundary.

Outputs
  docs/img/courts_map.png   two panels: every detection, and the density of
                            detections per 1 km hexagon (where the courts are)
  docs/courts_map.html      Leaflet map (OpenStreetMap background) with one
                            marker per detection (score, size, tile) and the
                            estimate in a corner box. Self-contained except for
                            Leaflet and the map tiles, loaded from the web.

Example:
  python3 scripts/make_map.py --estimate-dir runs/city/estimate_adjudicated
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyproj import Transformer

EPSG = 31983   # SIRGAS 2000 / UTM 23S, metric (same CRS as the tiles)


def rings(geom):
    """Outer rings of a GeoJSON Polygon or MultiPolygon (for drawing the boundary)."""
    if geom["type"] == "Polygon":
        return [geom["coordinates"][0]]
    return [poly[0] for poly in geom["coordinates"]]


def load(est_dir: Path, boundary: Path):
    """Detections as points (centre of each box polygon, lon/lat, with its
    properties), the estimate and the city boundary."""
    dets = json.loads((est_dir / "detections.geojson").read_text())["features"]
    est = json.loads((est_dir / "estimate.json").read_text())
    bnd = json.loads(boundary.read_text())["features"][0]["geometry"]
    pts = []
    for f in dets:
        ring = np.array(f["geometry"]["coordinates"][0][:-1])
        lon, lat = ring.mean(0)
        pts.append({"lon": lon, "lat": lat, **f["properties"]})
    return pts, est, bnd


def static_map(pts, bnd, est, out: Path):
    """Two panels in UTM km: every detection, and a hexbin of detections per
    ~1 km hexagon (45 hexagons across the city) to show where courts cluster."""
    tr = Transformer.from_crs(4326, EPSG, always_xy=True)
    x, y = tr.transform([p["lon"] for p in pts], [p["lat"] for p in pts])
    x, y = np.asarray(x) / 1000, np.asarray(y) / 1000          # km
    main = est["results"]["main"]
    lo, hi = main["total_difference_ci95"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 9.5))
    for ax in axes:
        for r in rings(bnd):
            bx, by = tr.transform(*np.array(r).T)
            ax.plot(np.asarray(bx) / 1000, np.asarray(by) / 1000, color="0.3", lw=0.8)
        ax.set_aspect("equal")
        ax.set_xlabel("UTM 23S easting (km)")
    axes[0].scatter(x, y, s=4, color="#c0392b", alpha=0.7, lw=0)
    axes[0].set_title(f"{len(pts):,} detected courts (2017 imagery, score >= "
                      f"{est['filters']['threshold']})", fontsize=11)
    axes[0].set_ylabel("UTM 23S northing (km)")
    hb = axes[1].hexbin(x, y, gridsize=45, mincnt=1, cmap="viridis",
                        extent=(axes[0].get_xlim() + axes[0].get_ylim()))
    fig.colorbar(hb, ax=axes[1], shrink=0.6, label="detected courts per hexagon")
    axes[1].set_title("Density (hexagons ~1 km)", fontsize=11)
    fig.suptitle(f"Outdoor tennis courts in São Paulo: estimate {main['total_difference']:,.0f} "
                 f"(95% CI {lo:,.0f}-{hi:,.0f})", fontsize=13)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tennis courts in São Paulo</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body, #map { height: 100%; margin: 0; }
  .box { background: #fff; padding: 8px 12px; border-radius: 6px; font: 13px/1.4 sans-serif;
         box-shadow: 0 1px 4px rgba(0,0,0,.3); max-width: 300px; }
</style></head>
<body><div id="map"></div>
<script>
const DATA = __DATA__;
const map = L.map('map').setView([-23.62, -46.63], 11);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom: 19, attribution: '&copy; OpenStreetMap contributors'}).addTo(map);
L.geoJSON(DATA.boundary, {style: {color: '#333', weight: 1.5, fill: false}}).addTo(map);
for (const p of DATA.points) {
  L.circleMarker([p.lat, p.lon], {radius: 4, color: '#c0392b', weight: 1, fillOpacity: 0.7})
   .bindPopup(`score ${p.score.toFixed(2)}<br>${p.length_m.toFixed(1)} x ${p.width_m.toFixed(1)} m` +
              `<br>tile ${p.tile_id}<br><a target="_blank" href="https://www.google.com/maps/@${p.lat},${p.lon},60m/data=!3m1!1e3">satellite view</a>`)
   .addTo(map);
}
const info = L.control({position: 'topright'});
info.onAdd = () => { const d = L.DomUtil.create('div', 'box'); d.innerHTML = DATA.summary; return d; };
info.addTo(map);
</script></body></html>
"""


def html_map(pts, bnd, est, out: Path):
    """Fill the HTML template with the points, boundary and summary as inline
    JSON, so the map is one file (Leaflet and tiles load from the web)."""
    main = est["results"]["main"]
    lo, hi = main["total_difference_ci95"]
    summary = (f"<b>Outdoor tennis courts, São Paulo (2017)</b><br>"
               f"Estimate: <b>{main['total_difference']:,.0f}</b> (95% CI {lo:,.0f}&ndash;{hi:,.0f})<br>"
               f"Markers: {len(pts):,} detections counted by the estimate "
               f"(score &ge; {est['filters']['threshold']}). The estimate corrects them with "
               f"the audit sample (missed and false courts).")
    data = {"points": [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in p.items()
                        if k in ("lon", "lat", "score", "length_m", "width_m", "tile_id")}
                       for p in pts],
            "boundary": bnd, "summary": summary}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(HTML.replace("__DATA__", json.dumps(data, separators=(",", ":"))))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--estimate-dir", required=True, help="output folder of estimate_count.py")
    p.add_argument("--boundary", default="data/boundary/sao_paulo_ibge.geojson")
    p.add_argument("--png", default="docs/img/courts_map.png")
    p.add_argument("--html", default="docs/courts_map.html")
    args = p.parse_args()
    pts, est, bnd = load(Path(args.estimate_dir), Path(args.boundary))
    static_map(pts, bnd, est, Path(args.png))
    html_map(pts, bnd, est, Path(args.html))
    print(f"{len(pts)} detections -> {args.png}, {args.html}")


if __name__ == "__main__":
    main()
