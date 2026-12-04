"""Photo -> avatar: track a reference image with GAGAvatar's image tracker and save it as an avatar .pt.

    python scripts/track_image.py --image photo.jpg                       # -> outputs/avatars/photo.{pt,png}, photo_vis.png
    python scripts/track_image.py --image photos/ --out_dir samples/images     # every .jpg / .png in a folder
    python scripts/infer.py --avatar outputs/avatars/photo.pt --audio samples/audio.wav ...

The tracker detects the head, crops it to 512 x 512, removes the background (matting; --no_matting keeps it) and
fits FLAME (shape, expression, jaw / head pose, eye pose) and the camera. Saved per image:
    <name>.pt       bbox, shapecode [300], expcode [100], posecode [6], eyecode [6], transform_matrix [3, 4],
                    image [3, 512, 512] in [0, 1], vis_image: the avatar file scripts/infer.py --avatar reads
    <name>.png      the cropped, matted image the avatar is built from
    <name>_vis.png  the fitted FLAME mesh over it: check the fit before using the avatar

Use a sharp, roughly frontal photo with the whole head visible, eyes open and mouth closed: the avatar keeps this
appearance, and the motion is applied on top of it.

Needs checkpoints/tracker/ (emica, vgghead, matting, face_alignment) and checkpoints/flame/FLAME_with_eye.pt; the
matting network also loads facebook/mask2former-swin-tiny-coco-instance from the Hugging Face cache (downloaded on
first use). Tracker code: third_party/gagavatar_track (GAGAvatar_track, CC BY-NC 4.0).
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
    """face_alignment loads its detector / landmark models from the torch hub cache; seed it from
    checkpoints/tracker/face_alignment so nothing is downloaded."""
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
    from engines import CoreEngine          # GAGAvatar_track (imported late: it loads heavy dependencies)
    tracker = CoreEngine(focal_length=12.0, device="cuda")

    os.makedirs(args.out_dir, exist_ok=True)
    failed = []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        image = torchvision.io.read_image(path, mode=torchvision.io.ImageReadMode.RGB).float().cuda()   # [3, H, W] 0-255
        try:
            result = tracker.track_image([image], [name], if_matting=not args.no_matting)
        except Exception as e:      # the tracker raises when it finds no head in the image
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
