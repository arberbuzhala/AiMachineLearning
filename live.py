#!/home/sunypi/face/venv/bin/python
"""Live demo: Edge Impulse object model (.eim) + YuNet/SFace face check on one webcam.

  ./live.py                          uses ~/fourthModel.eim, prints to the terminal
  ./live.py --eim ~/other.eim        use a different model
  ./live.py --log run1.csv           also write a CSV log (for the report)
  ./live.py --port 8080              video + labels in a browser (default); --port 0 turns it off
  ./live.py --show                   show a video window (needs a screen + opencv-python)
Stop the Edge Impulse runner first: only one program can use the webcam. Ctrl+C to quit.
"""
import argparse
import csv
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
from edge_impulse_linux.image import ImageImpulseRunner

import faceid

LATEST = {"jpg": None}  # newest annotated frame, as JPEG bytes
LOCK = threading.Lock()
PAGE = (b"<html><head><title>Live demo</title></head>"
        b"<body style='margin:0;background:#111'><img src='/stream' style='width:100%;max-width:960px'></body></html>")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path != "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(PAGE)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last = None
        try:
            while True:
                with LOCK:
                    jpg = LATEST["jpg"]
                if jpg is not None and jpg is not last:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                     % len(jpg) + jpg + b"\r\n")
                    last = jpg
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError):
            pass


def start_web(port):
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        ips = [ip for ip in subprocess.check_output(["hostname", "-I"], text=True).split() if ":" not in ip]
    except Exception:
        ips = []
    for ip in ips:
        print(f"Video: http://{ip}:{port}")


def annotate(frame, obj_line, face, ok):
    """Draw the object and face results on the frame (BGR)."""
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 54), (0, 0, 0), -1)
    cv2.putText(frame, obj_line, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    color = (0, 200, 0) if ok else (0, 140, 255)
    cv2.putText(frame, face, (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eim", default=os.path.expanduser("~/fourthModel.eim"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--every", type=int, default=5, help="run the face check every N frames")
    ap.add_argument("--threshold", type=float, default=faceid.THRESHOLD, help="face match cutoff")
    ap.add_argument("--min-conf", type=float, default=0.6, help="below this the object is 'uncertain'")
    ap.add_argument("--log", help="CSV file to write one row per frame")
    ap.add_argument("--port", type=int, default=8080, help="browser video port (0 = off)")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(faceid.ARBER):
        sys.exit("arber.npy not found. Run: ./faceid.py enroll enroll")
    arber = np.load(faceid.ARBER)
    det, rec = faceid.load_models()

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        sys.exit("Could not open the webcam. Is the Edge Impulse runner still running?")

    if args.port:
        start_web(args.port)

    logf = writer = None
    if args.log:
        logf = open(args.log, "w", newline="")
        writer = csv.writer(logf)
        writer.writerow(["time_s", "object", "object_score", "face", "face_similarity", "classify_ms"])

    face, sim = "no face", None
    n, t0, fps = 0, time.time(), 0.0
    try:
        with ImageImpulseRunner(args.eim) as runner:
            runner.init()
            # newer SDKs resize exactly like the Studio impulse; older ones use get_features_from_image
            get_features = (getattr(runner, "get_features_from_image_auto_studio_settings", None)
                            or runner.get_features_from_image)
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("\nCamera read failed.")
                    break

                # 1) object model (every frame)
                t = time.time()
                features, _ = get_features(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                res = runner.classify(features)
                ms = (time.time() - t) * 1000
                scores = res["result"]["classification"]
                obj = max(scores, key=scores.get)
                score = scores[obj]
                shown = obj if score >= args.min_conf else "uncertain"

                # 2) face check (every N frames; keep the last answer in between)
                if n % args.every == 0:
                    f = faceid.embed(det, rec, frame)
                    if f is None:
                        face, sim = "no face", None
                    else:
                        sim = faceid.similarity(rec, f, arber)
                        face = "arber" if sim >= args.threshold else "unknown"

                n += 1
                if n % 10 == 0:
                    fps = 10 / (time.time() - t0)
                    t0 = time.time()
                sim_txt = f" ({sim:.2f})" if sim is not None else ""
                line = f"object: {shown} ({score:.2f}) | face: {face}{sim_txt} | {fps:4.1f} fps"
                sys.stdout.write("\r" + line.ljust(72))
                sys.stdout.flush()

                if writer:
                    writer.writerow([f"{time.time():.3f}", obj, f"{score:.3f}", face,
                                     "" if sim is None else f"{sim:.3f}", f"{ms:.1f}"])
                if args.port or args.show:
                    annotate(frame, f"object: {shown} ({score:.2f})",
                             f"face: {face}{sim_txt}   {fps:.1f} fps", face == "arber")
                if args.port:
                    jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                    with LOCK:
                        LATEST["jpg"] = jpg
                if args.show:
                    cv2.imshow("live", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        print()
        cap.release()
        if logf:
            logf.close()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
