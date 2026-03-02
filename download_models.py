"""
Download Optional Model Files
==============================
Run this script to download optional (but recommended) models
that significantly improve detection accuracy.

Usage:
    python download_models.py
    python download_models.py --dlib-only
    python download_models.py --yolo-only
    python download_models.py --dnn-only
"""

import argparse
import urllib.request
import bz2
import os
from pathlib import Path

Path("models").mkdir(exist_ok=True)

MODELS = {
    "dlib": {
        "url": "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2",
        "output": "models/shape_predictor_68_face_landmarks.dat",
        "compressed": True,
        "description": "68-point facial landmark predictor (enables blink + precise head pose)"
    },
    "dnn_proto": {
        "url": "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
        "output": "models/deploy.prototxt",
        "compressed": False,
        "description": "OpenCV DNN face detector prototype"
    },
    "dnn_model": {
        "url": "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
        "output": "models/res10_300x300_ssd_iter_140000.caffemodel",
        "compressed": False,
        "description": "OpenCV DNN face detector model (better than Haar)"
    },
    "yolo_cfg": {
        "url": "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg",
        "output": "models/yolov3-tiny.cfg",
        "compressed": False,
        "description": "YOLOv3-tiny config (person detection)"
    },
    "yolo_weights": {
        "url": "https://pjreddie.com/media/files/yolov3-tiny.weights",
        "output": "models/yolov3-tiny.weights",
        "compressed": False,
        "description": "YOLOv3-tiny weights (35MB — best multi-person detection)"
    },
}


def download(key: str, info: dict):
    out = Path(info["output"])
    if out.exists():
        print(f"  ✓ Already exists: {out}")
        return

    print(f"\n  Downloading {key}: {info['description']}")
    print(f"  URL: {info['url']}")

    try:
        tmp = str(out) + (".bz2" if info["compressed"] else ".tmp")

        def progress(count, block, total):
            pct = min(count * block / max(total, 1) * 100, 100)
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            print(f"\r  [{bar}] {pct:.1f}%", end="", flush=True)

        urllib.request.urlretrieve(info["url"], tmp, reporthook=progress)
        print()

        if info["compressed"]:
            print("  Decompressing...")
            with bz2.open(tmp, "rb") as src, open(str(out), "wb") as dst:
                dst.write(src.read())
            os.remove(tmp)
        else:
            os.rename(tmp, str(out))

        print(f"  ✓ Saved: {out} ({out.stat().st_size // 1024} KB)")

    except Exception as e:
        print(f"\n  ✗ Failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Download model files")
    parser.add_argument("--dlib-only",  action="store_true")
    parser.add_argument("--yolo-only",  action="store_true")
    parser.add_argument("--dnn-only",   action="store_true")
    args = parser.parse_args()

    print("\n" + "="*55)
    print("  Model Downloader — AI Exam Proctoring System")
    print("="*55)

    if args.dlib_only:
        targets = ["dlib"]
    elif args.yolo_only:
        targets = ["yolo_cfg", "yolo_weights"]
    elif args.dnn_only:
        targets = ["dnn_proto", "dnn_model"]
    else:
        targets = list(MODELS.keys())

    for key in targets:
        download(key, MODELS[key])

    print("\n✓ Done. Run: python main.py --student-id STU001 --exam-id EXAM001\n")


if __name__ == "__main__":
    main()
