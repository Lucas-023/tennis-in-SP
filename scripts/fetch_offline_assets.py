"""Download everything the VM needs but cannot fetch itself (it has no internet).

  - Pretrained YOLO-OBB weights (DOTA v1, includes the "tennis court" class)
    -> offline/models/
  - Fonts Ultralytics downloads on first plot (Arial.ttf, Arial.Unicode.ttf)
    -> offline/fonts/   (copy to ~/.config/Ultralytics/ on the VM)

Python wheels are fetched separately with `pip download` once the VM's Python
version is known (see docs/pipeline.md, VM setup).

Run on the laptop (with internet), then copy the folder:
  python3 scripts/fetch_offline_assets.py
  scp -r offline lucasbb@<vm>:/raid/dataset/data_lucasbb/cloudwalk2/
"""

import argparse
import shutil
from pathlib import Path

DEFAULT_WEIGHTS = ["yolo11s-obb.pt", "yolo11m-obb.pt", "yolo11l-obb.pt",
                   "yolo26s-obb.pt", "yolo26m-obb.pt", "yolo26l-obb.pt"]
FONTS = ["Arial.ttf", "Arial.Unicode.ttf"]


def main():
    """Download the DOTA YOLO-OBB weights and the Ultralytics plotting fonts
    into offline/, to be copied to the GPU machine without internet."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="offline")
    p.add_argument("--weights", nargs="+", default=DEFAULT_WEIGHTS)
    args = p.parse_args()

    from ultralytics.utils import USER_CONFIG_DIR
    from ultralytics.utils.checks import check_font
    from ultralytics.utils.downloads import attempt_download_asset

    models = Path(args.out) / "models"
    fonts = Path(args.out) / "fonts"
    models.mkdir(parents=True, exist_ok=True)
    fonts.mkdir(parents=True, exist_ok=True)

    for w in args.weights:
        dst = models / w
        if dst.exists():
            print(f"[skip] {dst}")
            continue
        try:
            # Resolves the official GitHub release URL for this asset name.
            path = Path(attempt_download_asset(w))
            shutil.move(str(path), dst)
            print(f"[ok]   {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        except Exception as e:  # e.g. a model family not released for OBB
            print(f"[fail] {w}: {e}")

    for name in FONTS:
        try:
            src = Path(check_font(name))
            shutil.copy2(src, fonts / name)
            print(f"[ok]   {fonts / name}")
        except Exception as e:
            print(f"[fail] font {name}: {e}")
    print(f"On the VM: mkdir -p {USER_CONFIG_DIR.relative_to(Path.home()) if USER_CONFIG_DIR.is_relative_to(Path.home()) else USER_CONFIG_DIR}"
          f" && cp offline/fonts/* ~/.config/Ultralytics/")


if __name__ == "__main__":
    main()
