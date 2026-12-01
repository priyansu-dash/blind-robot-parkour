"""Convert an MP4 recording into a compact GIF for sharing.

    python scripts/make_gif.py media/phase3_waypoints.mp4 media/phase3_waypoints.gif
    python scripts/make_gif.py in.mp4 out.gif --width 720 --fps 12

Frames are read one at a time, downscaled, and subsampled to the target frame rate,
so long videos do not need to fit in memory at full resolution.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
import argparse

import imageio.v2 as imageio
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="input .mp4")
    ap.add_argument("dst", help="output .gif")
    ap.add_argument("--width", type=int, default=640, help="output width in pixels (height keeps the aspect ratio)")
    ap.add_argument("--fps", type=float, default=12.0, help="output frame rate")
    args = ap.parse_args()
    if not args.dst.lower().endswith(".gif"):
        ap.error("output must end in .gif")

    reader = imageio.get_reader(args.src)
    src_fps = float(reader.get_meta_data().get("fps", 25.0))
    step = max(1, round(src_fps / args.fps))
    frames = []
    for i, frame in enumerate(reader):
        if i % step:
            continue
        img = Image.fromarray(frame)
        height = round(img.height * args.width / img.width)
        img = img.resize((args.width, height), Image.LANCZOS)
        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=128))
    reader.close()
    if not frames:
        raise SystemExit(f"no frames read from {args.src}")

    duration_ms = round(1000 * step / src_fps)
    frames[0].save(args.dst, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0, optimize=True)
    print(f"wrote {args.dst}: {len(frames)} frames, {args.width}x{frames[0].height}, {1000 / duration_ms:.1f} fps")


if __name__ == "__main__":
    main()
