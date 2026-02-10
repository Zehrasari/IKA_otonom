import cv2
import threading
import time
import torch 
import numpy as np
import logging
import os
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

# ---------- AYARLAR ----------
SOURCE = "test_images/hedef.jpg"  # kamerayaysa 0 yazın
DISPLAY_SIZE = (640, 480)
INFERENCE_SIZE = (640, 640)
CONF_THRESHOLD = 0.25
FILTER_LABELS = {"koni", "hedef", "levha"}

# FPS EMA smoothing
FPS_EMA_ALPHA = 0.25

# ---------- MODEL YÜKLEME ----------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Cihaz: {device}")
model = YOLO("runs/detect/train5/weights/best.pt")

try:
    model.to(device)
except Exception as e:
    logging.warning(f"Model to({device}) failed: {e}")

# ---------- YAKALAMA İŞ PARÇACIĞI ----------
class ThreadedVideoCapture:
    def __init__(self, src=0):
        if isinstance(src, int) and os.name == 'nt':
            self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(src)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, DISPLAY_SIZE[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_SIZE[1])
        except Exception as e:
            logging.debug(f"Camera property set failed: {e}")
        self.stopped = False
        self.lock = threading.Lock()
        self.frame = None
        self.thread = threading.Thread(target=self.update, daemon=True) 
        self.thread.start()

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                self.stop()
                break
            with self.lock:
                self.frame = frame

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.stopped = True
        try:
            self.cap.release()
        except Exception as e:
            logging.debug(f"Camera release failed: {e}")

# ---------- ÇIKARIM İŞ PARÇACAĞI ----------
class InferenceWorker:
    def __init__(self, model, device, inference_size, conf_thresh):
        self.model = model
        self.device = device
        self.inference_size = inference_size
        self.conf_thresh = conf_thresh
        self.stopped = False
        self.lock = threading.Lock()
        self.annotated_frame = None
        self.fps = 0.0
        self.fps_ema = 0.0
        self.fps_alpha = FPS_EMA_ALPHA
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.input_frame = None
        self.is_busy = False
        self.thread.start()

    def submit(self, frame):
        with self.lock:
            self.input_frame = frame

    def run(self):
        prev = time.time()
        while not self.stopped:
            frame = None
            with self.lock:
                if self.input_frame is not None and not self.is_busy:
                    frame = self.input_frame
                    self.input_frame = None
                    self.is_busy = True
            if frame is None:
                time.sleep(0.005)
                continue

            # Çıkarım
            h_disp, w_disp = DISPLAY_SIZE[1], DISPLAY_SIZE[0]
            frame_disp = cv2.resize(frame, DISPLAY_SIZE)
            h_inf, w_inf = self.inference_size[1], self.inference_size[0]
            frame_inf = cv2.resize(frame_disp, self.inference_size)

            rgb = cv2.cvtColor(frame_inf, cv2.COLOR_BGR2RGB)

            try:
                results = self.model(rgb, imgsz=max(self.inference_size), device=self.device, conf=self.conf_thresh, verbose=False)
            except Exception as e:
                logging.warning(f"Inference failed with RGB input: {e}. Retrying with BGR frame.")
                try:
                    results = self.model(frame_inf, imgsz=max(self.inference_size), device=self.device, conf=self.conf_thresh, verbose=False)
                except Exception as e2:
                    logging.exception(f"Inference retry failed: {e2}")
                    self.is_busy = False
                    continue

            annotated = frame_disp.copy()

            try:
                r = results[0]
                boxes = getattr(r, 'boxes', [])
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    label = self.model.names[cls] if hasattr(self.model, 'names') else str(cls)

                    # ----- DÜZELTME MANTIĞI (BUG FIX) -----
                    scale_x = w_disp / w_inf
                    scale_y = h_disp / h_inf

                    x1d = int(x1 * scale_x)
                    x2d = int(x2 * scale_x)
                    y1d = int(y1 * scale_y)
                    y2d = int(y2 * scale_y)

                    w_obj = x2d - x1d
                    h_obj = y2d - y1d
                    if h_obj > 0:
                        aspect_ratio = w_obj / h_obj
                    else:
                        aspect_ratio = 1.0

                    if label in FILTER_LABELS:
                        obj_center_x = (x1d + x2d) // 2
                        obj_center_y = (y1d + y2d) // 2

                        if label == "hedef":
                            # Hedef - Sniper nişangahı
                            diameter_px = int(np.hypot(w_obj, h_obj))
                            color = (0, 0, 255)  # Kırmızı
                            
                            # Dış daire
                            cv2.circle(annotated, (obj_center_x, obj_center_y), 12, color, 2)
                            # İç daire
                            cv2.circle(annotated, (obj_center_x, obj_center_y), 6, color, 2)
                            # Crosshair
                            cross_size = 15
                            cv2.line(annotated, (obj_center_x - cross_size, obj_center_y), (obj_center_x + cross_size, obj_center_y), color, 2)
                            cv2.line(annotated, (obj_center_x, obj_center_y - cross_size), (obj_center_x, obj_center_y + cross_size), color, 2)
                            # Merkez nokta
                            cv2.circle(annotated, (obj_center_x, obj_center_y), 3, color, -1)
                            
                            label_text = f"{label} {conf:.2f} DIA:{diameter_px}px"
                            color_box = (0, 0, 255)
                            thickness = 3

                        elif label == "levha":
                            # Levha - Yeşil kutu
                            diameter_px = int(np.hypot(w_obj, h_obj))
                            color_box = (0, 200, 0)
                            label_text = f"{label} {conf:.2f} DIA:{diameter_px}px"
                            thickness = 2

                        else:
                            # Koni - Yeşil kutu
                            color_box = (0, 255, 0)
                            label_text = f"{label} {conf:.2f}"
                            thickness = 2

                        cv2.rectangle(annotated, (x1d, y1d), (x2d, y2d), color_box, thickness)
                        cv2.putText(annotated, label_text, (x1d, max(15, y1d - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_box, 1)

            except Exception as e:
                logging.exception("Postprocessing failed: %s", e)

            now = time.time()
            raw_fps = 1.0 / (now - prev) if now - prev > 0 else 0.0
            if self.fps_ema == 0.0:
                self.fps_ema = raw_fps
            else:
                self.fps_ema = (self.fps_alpha * raw_fps) + (1 - self.fps_alpha) * self.fps_ema
            self.fps = self.fps_ema
            prev = now

            with self.lock:
                self.annotated_frame = annotated
                self.is_busy = False

    def get_annotated(self):
        with self.lock:
            return None if self.annotated_frame is None else self.annotated_frame.copy(), self.fps

    def stop(self):
        self.stopped = True

# ---------- ANA DÖNGÜ ----------
def main():
    cap = ThreadedVideoCapture(SOURCE)
    worker = InferenceWorker(model, device, INFERENCE_SIZE, CONF_THRESHOLD)

    try:
        while True:
            frame = cap.read()
            if frame is None:
                time.sleep(0.01)
                continue

            worker.submit(frame)

            annotated, fps = worker.get_annotated()
            if annotated is None:
                display = cv2.resize(frame, DISPLAY_SIZE)
            else:
                display = annotated

            cv2.putText(display, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            cv2.imshow("IKA Otonom - Akilli Tespit", display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.stop()
        worker.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()