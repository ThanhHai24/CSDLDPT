"""
02_extract_features.py
────────────────────────────────────────────
Trích xuất đặc trưng từ r-frames.

Features:
    • HSV Histogram
    • LBP Histogram
    • Edge Density
    • Hu Moments
    • Color Moments (mean, std, skewness per channel)
    • Optical Flow Histogram (motion)

Pipeline:
    frames table
        ↓
    load frame images
        ↓
    extract features
        ↓
    save .npy vectors
        ↓
    features table
"""

import os
import cv2
import time
import traceback
import multiprocessing as mp

import numpy as np
import mysql.connector

from tqdm import tqdm
from pathlib import Path
from collections import defaultdict

from skimage.feature import local_binary_pattern


# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════

VECTOR_DIR = "db/vectors"

NUM_WORKERS = min(18, os.cpu_count() or 8)

DB_BATCH_SIZE = 200

FLOW_BINS = 16

DB_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "Thanhhai2004@",
    "database": "video_db",
    "charset": "utf8mb4"
}

os.makedirs(VECTOR_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════
# DATABASE
# ══════════════════════════════════════════════════════════════

def get_connection():

    return mysql.connector.connect(**DB_CONFIG)

def create_tables():

    conn = get_connection()

    cur = conn.cursor()

    # =====================================================
    # FEATURES
    # =====================================================

    cur.execute("""
        CREATE TABLE IF NOT EXISTS features (

            id INT AUTO_INCREMENT PRIMARY KEY,

            frame_id INT,

            feature_type VARCHAR(100),

            vector_path TEXT,

            vector_dim INT,

            created_at TIMESTAMP
                DEFAULT CURRENT_TIMESTAMP,

            UNIQUE KEY uniq_feature (
                frame_id,
                feature_type
            ),

            FOREIGN KEY (frame_id)
                REFERENCES frames(id)
                ON DELETE CASCADE
        )
    """)

    conn.commit()

    cur.close()

    conn.close()

def get_all_frames():

    conn = get_connection()

    cur = conn.cursor(dictionary=True)

    cur.execute("""
        SELECT
            f.*,
            v.filename
        FROM frames f
        JOIN videos v
            ON f.video_id = v.id
        ORDER BY
            f.video_id,
            f.frame_index
    """)

    rows = cur.fetchall()

    cur.close()
    conn.close()

    return rows


def get_extracted_pairs():

    conn = get_connection()

    cur = conn.cursor()

    cur.execute("""
        SELECT
            frame_id,
            feature_type
        FROM features
    """)

    rows = cur.fetchall()

    cur.close()
    conn.close()

    return set(rows)


def batch_insert_features(conn, rows):

    cur = conn.cursor()

    cur.executemany("""
        INSERT INTO features (
            frame_id,
            feature_type,
            vector_path,
            vector_dim
        )
        VALUES (%s,%s,%s,%s)
    """, rows)

    conn.commit()

    cur.close()


# ══════════════════════════════════════════════════════════════
# FEATURES
# ══════════════════════════════════════════════════════════════

def normalize_vector(vec):

    vec = vec.astype(np.float32)

    norm = np.linalg.norm(vec)

    return vec / (norm + 1e-9)


def extract_hsv_histogram(
        image,
        bins=(8, 4, 4)):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    hist = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        bins,
        [0, 180, 0, 256, 0, 256]
    )

    hist = cv2.normalize(hist, hist)

    return normalize_vector(
        hist.flatten()
    )


def extract_lbp_histogram(
        image,
        radius=1,
        n_points=8,
        bins=64):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    lbp = local_binary_pattern(
        gray,
        n_points,
        radius,
        method="uniform"
    )

    hist, _ = np.histogram(
        lbp.ravel(),
        bins=bins,
        range=(0, bins)
    )

    hist = hist.astype(np.float32)

    hist /= (hist.sum() + 1e-6)

    return normalize_vector(hist)


def extract_edge_density(
        image,
        low=50,
        high=150,
        grid=(4, 4)):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    edges = cv2.Canny(
        gray,
        low,
        high
    )

    gx, gy = grid

    H, W = edges.shape

    ch = H // gy
    cw = W // gx

    edges = edges[
        :gy * ch,
        :gx * cw
    ]

    cells = edges.reshape(
        gy,
        ch,
        gx,
        cw
    )

    density = (
        cells.mean(axis=(1, 3))
        /
        255.0
    )

    return normalize_vector(
        density.ravel()
    )


def extract_hu_moments(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    _, bw = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    hu = cv2.HuMoments(
        cv2.moments(bw)
    ).flatten()

    hu = (
        -np.sign(hu)
        *
        np.log10(np.abs(hu) + 1e-10)
    )

    return normalize_vector(hu)


def extract_color_moments(
        image,
        colorspace="HSV"):
    """
    Tính Color Moments trên mỗi kênh màu:
        • Mean      – moment bậc 1 (màu trung bình)
        • Std       – moment bậc 2 (độ phân tán)
        • Skewness  – moment bậc 3 (độ lệch phân phối)

    Args:
        image      : ảnh BGR (numpy ndarray)
        colorspace : "HSV" (mặc định) hoặc "RGB"

    Returns:
        vector float32 độ dài 9
        (3 kênh × 3 moments)
    """

    if colorspace == "HSV":
        converted = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2HSV
        )
    else:
        converted = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

    moments = []

    for c in range(3):

        channel = converted[:, :, c].astype(
            np.float32
        )

        mean = channel.mean()

        std = channel.std()

        # skewness = E[(X - μ)^3] ^ (1/3)  (giữ dấu)
        diff = channel - mean
        skew_raw = (diff ** 3).mean()
        skew = (
            np.sign(skew_raw)
            * np.cbrt(np.abs(skew_raw))
        )

        moments.extend([mean, std, skew])

    vec = np.array(moments, dtype=np.float32)

    return normalize_vector(vec)


# ══════════════════════════════════════════════════════════════
# OPTICAL FLOW
# ══════════════════════════════════════════════════════════════

def extract_optical_flow(
        prev_img,
        curr_img):

    prev_gray = cv2.cvtColor(
        prev_img,
        cv2.COLOR_BGR2GRAY
    )

    curr_gray = cv2.cvtColor(
        curr_img,
        cv2.COLOR_BGR2GRAY
    )

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0
    )

    mag, ang = cv2.cartToPolar(
        flow[..., 0],
        flow[..., 1]
    )

    hist, _ = np.histogram(
        ang,
        bins=FLOW_BINS,
        range=(0, 2*np.pi),
        weights=mag
    )

    hist = hist.astype(np.float32)

    hist /= (hist.sum() + 1e-6)

    mag_stats = np.array([
        mag.mean(),
        mag.std(),
        mag.max(),
        np.percentile(mag, 75)
    ], dtype=np.float32)

    feat = np.concatenate([
        hist,
        mag_stats
    ])

    return normalize_vector(feat)


# ══════════════════════════════════════════════════════════════
# SAVE VECTOR
# ══════════════════════════════════════════════════════════════

def save_vector(
        frame_id,
        feature_name,
        vector):

    filename = (
        f"{frame_id}_{feature_name}.npy"
    )

    path = os.path.join(
        VECTOR_DIR,
        filename
    )

    np.save(path, vector)

    return path


# ══════════════════════════════════════════════════════════════
# GROUP BY VIDEO
# ══════════════════════════════════════════════════════════════

def group_frames_by_video(frames):

    grouped = defaultdict(list)

    for row in frames:

        grouped[row["video_id"]].append(row)

    return grouped


# ══════════════════════════════════════════════════════════════
# PROCESS VIDEO
# ══════════════════════════════════════════════════════════════

def process_video(item):

    video_id, frames = item

    try:

        insert_rows = []

        prev_image = None

        for row in frames:

            frame_id = row["id"]

            image = cv2.imread(
                row["frame_path"]
            )

            if image is None:
                continue

            features = {
                "hsv_histogram":
                    extract_hsv_histogram(image),

                "lbp_histogram":
                    extract_lbp_histogram(image),

                "edge_density":
                    extract_edge_density(image),

                "hu_moments":
                    extract_hu_moments(image),

                "color_moments":
                    extract_color_moments(image)
            }

            # optical flow
            if prev_image is not None:

                features["optical_flow"] = (
                    extract_optical_flow(
                        prev_image,
                        image
                    )
                )

            prev_image = image

            for feat_name, vector in features.items():

                vec_path = save_vector(
                    frame_id,
                    feat_name,
                    vector
                )

                insert_rows.append((
                    frame_id,
                    feat_name,
                    vec_path,
                    len(vector)
                ))

        return {
            "success": True,
            "video_id": video_id,
            "rows": insert_rows
        }

    except Exception:

        return {
            "success": False,
            "video_id": video_id,
            "error": traceback.format_exc()
        }


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def build_features():

    create_tables()

    frames = get_all_frames()

    grouped = group_frames_by_video(frames)

    print(f"\n{'═'*60}")
    print(f"🎞 Videos : {len(grouped)}")
    print(f"🖼 Frames : {len(frames)}")
    print(f"⚙ Workers: {NUM_WORKERS}")
    print(f"{'═'*60}\n")

    conn = get_connection()

    pending = []

    ok = 0
    err = 0

    t0 = time.perf_counter()

    ctx = mp.get_context("spawn")

    with ctx.Pool(NUM_WORKERS) as pool:

        jobs = pool.imap_unordered(
            process_video,
            grouped.items(),
            chunksize=1
        )

        pbar = tqdm(
            jobs,
            total=len(grouped),
            desc="Extracting Features",
            unit="video"
        )

        for result in pbar:

            if result["success"]:

                ok += 1

                pending.extend(
                    result["rows"]
                )

                if len(pending) >= DB_BATCH_SIZE:

                    batch_insert_features(
                        conn,
                        pending
                    )

                    pending.clear()

                pbar.set_postfix(
                    ok=ok,
                    err=err
                )

            else:

                err += 1

                pbar.write(
                    f"[ERROR] video {result['video_id']}"
                )

                pbar.write(
                    result["error"].splitlines()[-1]
                )

    if pending:

        batch_insert_features(
            conn,
            pending
        )

    conn.close()

    elapsed = time.perf_counter() - t0

    print(f"\n{'═'*60}")
    print(f"✅ Success : {ok}")
    print(f"❌ Errors  : {err}")
    print(f"⏱ Time    : {elapsed:.2f}s")
    print(f"{'═'*60}")


if __name__ == "__main__":

    mp.freeze_support()

    build_features()