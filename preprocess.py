"""
01_preprocess.py
────────────────────────────────────────────
Video preprocessing + YOLOv8 Segmentation

✔ Dùng YOLOv8m-seg để tách động vật
✔ Chạy full-resolution trước khi resize
✔ Foreground extraction ổn định hơn bản trước
✔ Lưu foreground frame vào disk
✔ Lưu metadata vào MySQL

Requirements:
    pip install ultralytics
    pip install opencv-python numpy tqdm
    pip install mysql-connector-python

Model:
    yolov8m-seg.pt
"""

import os
import cv2
import time
import uuid
import traceback

import numpy as np
import mysql.connector

from tqdm import tqdm
from pathlib import Path

from ultralytics import YOLO


# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════

VIDEO_DIR = "data/videos"

FRAME_DIR = "db/frames"

YOLO_MODEL = "yolov8m-seg.pt"

SUPPORTED_EXT = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv"
}

RESIZE_DIM = (224, 224)

SAMPLE_FPS = 2

TRIM_RATIO = 0.15

BLUR_THRESHOLD = 20.0

DARK_THRESHOLD = 10

CONF_THRESHOLD = 0.15

MASK_THRESHOLD = 0.4

DEVICE = (
    0
    if __import__("torch").cuda.is_available()
    else "cpu"
)

DB_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "Thanhhai2004@",
    "database": "video_db",
    "charset": "utf8mb4"
}

os.makedirs(FRAME_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════
# YOLO MODEL
# ══════════════════════════════════════════════════════════════

_model = None


def get_model():

    global _model

    if _model is None:

        print("\n🧠 Loading YOLO segmentation model...")

        _model = YOLO(YOLO_MODEL)

        print(f"✅ YOLO loaded on {DEVICE}")

    return _model


# ══════════════════════════════════════════════════════════════
# DATABASE
# ══════════════════════════════════════════════════════════════

def get_connection():

    return mysql.connector.connect(**DB_CONFIG)


def create_tables():

    conn = get_connection()

    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS videos (

            id INT AUTO_INCREMENT PRIMARY KEY,

            uuid VARCHAR(64) UNIQUE,

            filename VARCHAR(255),

            filepath TEXT,

            category VARCHAR(100),

            fps FLOAT,

            total_frames INT,

            duration FLOAT,

            width INT,

            height INT,

            created_at TIMESTAMP
                DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS frames (

            id INT AUTO_INCREMENT PRIMARY KEY,

            video_id INT,

            frame_index INT,

            timestamp_sec FLOAT,

            frame_path TEXT,

            width INT,

            height INT,

            blur_score FLOAT,

            brightness FLOAT,

            created_at TIMESTAMP
                DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY(video_id)
                REFERENCES videos(id)
                ON DELETE CASCADE
        )
    """)

    conn.commit()

    cur.close()
    conn.close()


# ══════════════════════════════════════════════════════════════
# DISCOVER VIDEOS
# ══════════════════════════════════════════════════════════════

def discover_videos():

    videos = []

    for root, _, files in os.walk(VIDEO_DIR):

        for file in files:

            ext = Path(file).suffix.lower()

            if ext not in SUPPORTED_EXT:
                continue

            full_path = os.path.join(root, file)

            category = Path(root).name

            videos.append({
                "filename": file,
                "filepath": full_path,
                "category": category
            })

    return videos


# ══════════════════════════════════════════════════════════════
# QUALITY CHECK
# ══════════════════════════════════════════════════════════════

def compute_blur_score(gray):

    return cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()


def compute_brightness(gray):

    return gray.mean()


# ══════════════════════════════════════════════════════════════
# FOREGROUND EXTRACTION
# ══════════════════════════════════════════════════════════════

def extract_foreground(frame):

    model = get_model()

    H, W = frame.shape[:2]

    results = model.predict(

        frame,

        conf=CONF_THRESHOLD,

        verbose=False,

        retina_masks=True,

        device=DEVICE
    )

    result = results[0]

    if result.masks is None or result.boxes is None:

        return frame

    masks = result.masks.data.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()

    if len(masks) == 0:

        return frame

    # Lọc chỉ lấy các loài động vật trong dataset:
    # 14: bird (duck), 15: cat, 16: dog, 17: horse, 20: elephant
    allowed_classes = {14, 15, 16, 17, 20}
    valid_masks = [m for m, cls_id in zip(masks, classes) if int(cls_id) in allowed_classes]

    if len(valid_masks) == 0:

        return frame

    final_mask = np.zeros(
        (H, W),
        dtype=np.uint8
    )

    # merge các masks hợp lệ
    for mask in valid_masks:

        mask = cv2.resize(
            mask,
            (W, H)
        )

        mask = (
            mask > MASK_THRESHOLD
        ).astype(np.uint8)

        final_mask = np.maximum(
            final_mask,
            mask
        )

    final_mask = (
        final_mask * 255
    ).astype(np.uint8)

    # morphology cleanup
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    final_mask = cv2.morphologyEx(
        final_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    final_mask = cv2.morphologyEx(
        final_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # foreground extraction
    foreground = cv2.bitwise_and(
        frame,
        frame,
        mask=final_mask
    )

    return foreground


# ══════════════════════════════════════════════════════════════
# PROCESS VIDEO
# ══════════════════════════════════════════════════════════════

def process_video(video_info):

    try:

        filepath = video_info["filepath"]

        filename = video_info["filename"]

        category = video_info["category"]

        video_uuid = str(uuid.uuid4())

        cap = cv2.VideoCapture(filepath)

        if not cap.isOpened():

            raise Exception(
                f"Cannot open video: {filepath}"
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        duration = (
            total_frames / fps
            if fps > 0 else 0
        )

        interval = max(
            1,
            round(fps / SAMPLE_FPS)
        )

        start_frame = int(
            total_frames * TRIM_RATIO
        )

        end_frame = int(
            total_frames * (1 - TRIM_RATIO)
        )

        category_dir = os.path.join(
            FRAME_DIR,
            category
        )

        os.makedirs(
            category_dir,
            exist_ok=True
        )

        video_stem = Path(filename).stem

        frame_rows = []

        frame_idx = 0

        saved_idx = 0

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            if (
                start_frame <= frame_idx <= end_frame
                and
                frame_idx % interval == 0
            ):

                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                blur_score = compute_blur_score(gray)

                brightness = compute_brightness(gray)

                # remove blur frames
                if blur_score < BLUR_THRESHOLD:

                    frame_idx += 1
                    continue

                # remove dark frames
                if brightness < DARK_THRESHOLD:

                    frame_idx += 1
                    continue

                # YOLO segmentation trên frame gốc
                foreground = extract_foreground(
                    frame
                )

                # resize sau segmentation
                foreground = cv2.resize(
                    foreground,
                    RESIZE_DIM
                )

                frame_name = (
                    f"{video_stem}_"
                    f"frame_{saved_idx:05d}.jpg"
                )

                frame_path = os.path.join(
                    category_dir,
                    frame_name
                )

                cv2.imwrite(
                    frame_path,
                    foreground
                )

                timestamp_sec = (
                    frame_idx / fps
                )

                frame_rows.append({

                    "frame_index":
                        frame_idx,

                    "timestamp_sec":
                        timestamp_sec,

                    "frame_path":
                        frame_path,

                    "width":
                        RESIZE_DIM[0],

                    "height":
                        RESIZE_DIM[1],

                    "blur_score":
                        float(blur_score),

                    "brightness":
                        float(brightness)
                })

                saved_idx += 1

            frame_idx += 1

        cap.release()

        return {

            "success": True,

            "video": {

                "uuid": video_uuid,

                "filename": filename,

                "filepath": filepath,

                "category": category,

                "fps": fps,

                "total_frames": total_frames,

                "duration": duration,

                "width": width,

                "height": height
            },

            "frames": frame_rows
        }

    except Exception:

        return {

            "success": False,

            "filepath": video_info["filepath"],

            "error": traceback.format_exc()
        }


# ══════════════════════════════════════════════════════════════
# INSERT DATABASE
# ══════════════════════════════════════════════════════════════

def insert_video(conn, video_data):

    cur = conn.cursor()

    cur.execute("""
        INSERT INTO videos (

            uuid,
            filename,
            filepath,
            category,
            fps,
            total_frames,
            duration,
            width,
            height

        )
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """, (

        video_data["uuid"],
        video_data["filename"],
        video_data["filepath"],
        video_data["category"],
        video_data["fps"],
        video_data["total_frames"],
        video_data["duration"],
        video_data["width"],
        video_data["height"]
    ))

    conn.commit()

    video_id = cur.lastrowid

    cur.close()

    return video_id


def insert_frames(
        conn,
        video_id,
        frame_rows):

    cur = conn.cursor()

    values = []

    for row in frame_rows:

        values.append((
            video_id,
            row["frame_index"],
            row["timestamp_sec"],
            row["frame_path"],
            row["width"],
            row["height"],
            row["blur_score"],
            row["brightness"]
        ))

    cur.executemany("""
        INSERT INTO frames (

            video_id,
            frame_index,
            timestamp_sec,
            frame_path,
            width,
            height,
            blur_score,
            brightness

        )
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
    """, values)

    conn.commit()

    cur.close()


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def preprocess_dataset():

    create_tables()

    videos = discover_videos()

    print(f"\n{'═'*60}")
    print(f"🎞 Videos found : {len(videos)}")
    print(f"🧠 Device        : {DEVICE}")
    print(f"{'═'*60}\n")

    conn = get_connection()

    ok = 0
    err = 0

    total_frames = 0

    t0 = time.perf_counter()

    for video_info in tqdm(
            videos,
            desc="Preprocessing",
            unit="video"):

        result = process_video(video_info)

        if result["success"]:

            video_id = insert_video(
                conn,
                result["video"]
            )

            insert_frames(
                conn,
                video_id,
                result["frames"]
            )

            total_frames += len(
                result["frames"]
            )

            ok += 1

        else:

            err += 1

            print("\n[ERROR]")

            print(result["filepath"])

            print(result["error"])

    conn.close()

    elapsed = time.perf_counter() - t0

    print(f"\n{'═'*60}")
    print(f"✅ Success videos : {ok}")
    print(f"❌ Failed videos  : {err}")
    print(f"🖼 Total frames   : {total_frames}")
    print(f"⏱ Time            : {elapsed:.2f}s")
    print(f"{'═'*60}")


if __name__ == "__main__":

    preprocess_dataset()