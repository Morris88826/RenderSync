"""Make an avatar from a photo with GAGAvatar's image tracker.

    python scripts/track_image.py --image photo.jpg                            # -> outputs/avatars/
    python scripts/track_image.py --image photos/ --out_dir samples/images     # all .jpg / .png in a folder

Saves for each image:
    <name>.pt       avatar for scripts/infer.py --avatar (image, FLAME parameters, camera)
    <name>.png      cropped and matted image
    <name>_vis.png  fitted FLAME mesh, to check the tracking

Works best with a sharp, frontal photo with eyes open and mouth closed. Needs checkpoints/tracker/ and
checkpoints/flame/FLAME_with_eye.pt.
"""
import argparse
import os
import shutil
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "gagavatar_track"))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def install_fan_weights():
    """Copy the face_alignment weights to the torch hub cache so they are not downloaded."""
    src = os.path.join(ROOT, "checkpoints", "tracker", "face_alignment")
    dst = os.path.join(torch.hub.get_dir(), "checkpoints")
    if not os.path.isdir(src):
        return
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        if not os.path.exists(os.path.join(dst, f)):
            shutil.copy(os.path.join(src, f), dst)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True, help="an image, or a folder of images")
    p.add_argument("--out_dir", default="outputs/avatars")
    p.add_argument("--no_matting", action="store_true", help="keep the background")
    args = p.parse_args()

    if os.path.isdir(args.image):
        paths = sorted(os.path.join(args.image, f) for f in os.listdir(args.image) if f.lower().endswith(IMAGE_EXTS))
    else:
        assert args.image.lower().endswith(IMAGE_EXTS), f"not an image: {args.image}"
        paths = [args.image]
    assert paths, f"no images in {args.image}"

    warnings.filterwarnings("ignore")
    install_fan_weights()
    from engines import CoreEngine          # slow import
    tracker = CoreEngine(focal_length=12.0, device="cuda")

    os.makedirs(args.out_dir, exist_ok=True)
    failed = []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        image = torchvision.io.read_image(path, mode=torchvision.io.ImageReadMode.RGB).float().cuda()   # [3, H, W] 0-255
        try:
            result = tracker.track_image([image], [name], if_matting=not args.no_matting)
        except Exception as e:      # no head found
            result, why = None, f"{type(e).__name__}: {e}"
        else:
            why = "no head found"
        if not result or name not in result:
            failed.append((path, why))
            print(f"{path}: not tracked ({why})")
            continue
        data = {k: torch.tensor(v).float() if isinstance(v, np.ndarray) else v for k, v in result[name].items()}
        out = os.path.join(args.out_dir, name)
        torch.save(data, out + ".pt")
        torchvision.utils.save_image(data["image"], out + ".png")
        torchvision.utils.save_image(data["vis_image"], out + "_vis.png")
        print(f"{path} -> {out}.pt  (check {out}_vis.png)")

    if failed:
        print(f"\n{len(failed)} of {len(paths)} image(s) not tracked:")
        for path, why in failed:
            print(f"  {path}: {why}")


if __name__ == "__main__":
    main()
