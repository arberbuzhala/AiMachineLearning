#!/home/sunypi/face/venv/bin/python
"""Face enrollment and threshold check, using OpenCV YuNet (detector) + SFace (recognizer).

  ./faceid.py enroll enroll          build arber.npy from the photos in ./enroll
  ./faceid.py check kids             similarity of every photo in ./kids to arber.npy
  ./faceid.py check others --threshold 0.4
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
YUNET = os.path.join(HERE, "models", "face_detection_yunet_2023mar.onnx")
SFACE = os.path.join(HERE, "models", "face_recognition_sface_2021dec.onnx")
ARBER = os.path.join(HERE, "arber.npy")
THRESHOLD = 0.363  # OpenCV's suggested cosine-similarity cutoff; tune with `check`


def load_models():
    det = cv2.FaceDetectorYN.create(YUNET, "", (320, 320), 0.8, 0.3, 5000)
    rec = cv2.FaceRecognizerSF.create(SFACE, "")
    return det, rec


def embed(det, rec, img):
    """Fingerprint (1x128) of the largest face in a BGR image, or None if no face."""
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None:
        return None
    face = max(faces, key=lambda f: f[2] * f[3])  # biggest box
    return rec.feature(rec.alignCrop(img, face))


def similarity(rec, a, b):
    """Cosine similarity: higher means more alike."""
    return rec.match(a, b, cv2.FaceRecognizerSF_FR_COSINE)


def read_image(path, max_width=960):
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    if w > max_width:
        img = cv2.resize(img, (max_width, int(h * max_width / w)))
    return img


def images_in(folder):
    paths = []
    for ext in ("jpg", "jpeg", "png"):
        paths += glob.glob(os.path.join(folder, "*." + ext))
        paths += glob.glob(os.path.join(folder, "*." + ext.upper()))
    return sorted(set(paths))


def unit(v):
    return v / np.linalg.norm(v)


def enroll(folder):
    det, rec = load_models()
    feats = []
    for path in images_in(folder):
        img = read_image(path)
        f = embed(det, rec, img) if img is not None else None
        name = os.path.basename(path)
        if f is None:
            print(f"  skipped (no face found): {name}")
        else:
            feats.append(unit(f))
            print(f"  ok: {name}")
    if not feats:
        sys.exit(f"No faces found in {folder}")
    if len(feats) < 5:
        print(f"Warning: only {len(feats)} usable photos; 5-10 is better.")

    mean = np.mean(feats, axis=0).astype(np.float32)
    np.save(ARBER, mean)
    print(f"Saved {ARBER} from {len(feats)} photos.")

    if len(feats) >= 3:  # sanity check: each photo vs the average of the others
        sims = []
        for i, f in enumerate(feats):
            others = np.mean([g for j, g in enumerate(feats) if j != i], axis=0).astype(np.float32)
            sims.append(similarity(rec, f, others))
        print(f"Each photo vs the others: min {min(sims):.2f}, mean {np.mean(sims):.2f}, "
              f"max {max(sims):.2f}  (threshold {THRESHOLD})")


def check(folder, threshold):
    if not os.path.exists(ARBER):
        sys.exit("arber.npy not found. Run: ./faceid.py enroll enroll")
    arber = np.load(ARBER)
    det, rec = load_models()
    sims, no_face = [], 0
    for path in images_in(folder):
        img = read_image(path)
        f = embed(det, rec, img) if img is not None else None
        name = os.path.basename(path)
        if f is None:
            no_face += 1
            print(f"{name:40s} no face")
            continue
        s = similarity(rec, f, arber)
        sims.append(s)
        print(f"{name:40s} {s:6.3f}  {'MATCH' if s >= threshold else '-'}")
    if sims:
        matches = sum(s >= threshold for s in sims)
        print(f"\n{folder}: {len(sims)} faces ({no_face} photos had no face)")
        print(f"similarity min {min(sims):.3f}, mean {np.mean(sims):.3f}, max {max(sims):.3f}")
        print(f"matched arber at threshold {threshold}: {matches} of {len(sims)}")
    else:
        print(f"No faces found in {folder}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("enroll")
    e.add_argument("folder")
    c = sub.add_parser("check")
    c.add_argument("folder")
    c.add_argument("--threshold", type=float, default=THRESHOLD)
    a = ap.parse_args()
    if a.cmd == "enroll":
        enroll(a.folder)
    else:
        check(a.folder, a.threshold)
