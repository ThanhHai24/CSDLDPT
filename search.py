"""
03_search.py
────────────────────────────────────────────
Content-Based Video Retrieval (CBVR)

Pipeline:
    query video
        ↓
    YOLO segmentation
        ↓
    foreground frames
        ↓
    extract features
        ↓
    compare with database
        ↓
    ranking

Features:
    • HSV Histogram
    • LBP Histogram
    • Edge Density
    • Hu Moments
    • Color Moments
    • Optical Flow

Search:
    • Frame-level retrieval
    • Multi-feature fusion
    • Top-frame aggregation
"""

import os
import sys
import cv2
import time

import numpy as np
import mysql.connector

from ultralytics import YOLO

from collections import defaultdict
from skimage.feature import local_binary_pattern
from fastdtw import fastdtw


# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════

YOLO_MODEL = "yolov8m-seg.pt"

DEVICE = (
    0
    if __import__("torch").cuda.is_available()
    else "cpu"
)

CONF_THRESHOLD = 0.15

MASK_THRESHOLD = 0.4

SAMPLE_FPS = 2

MAX_FRAMES = 60

RESIZE_DIM = (224, 224)

FLOW_BINS = 16

TOP_K = 5

TRIM_RATIO = 0.15

BLUR_THRESHOLD = 20.0

DARK_THRESHOLD = 10

TOP_FRAME_PERCENT = 0.3

DB_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "Thanhhai2004@",
    "database": "video_db",
    "charset": "utf8mb4"
}

FEATURE_WEIGHTS = {

    "hsv_histogram": 0.15,

    "lbp_histogram": 0.25,

    "edge_density": 0.10,

    "hu_moments": 0.10,

    "color_moments": 0.10,

    "optical_flow": 0.30
}


# ══════════════════════════════════════════════════════════════
# YOLO
# ══════════════════════════════════════════════════════════════

_model = None


def get_model():

    global _model

    if _model is None:

        print("\n🧠 Loading YOLO segmentation model...")

        _model = YOLO(YOLO_MODEL)

        print(f"✅ YOLO loaded on {DEVICE}")

    return _model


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
# DATABASE
# ══════════════════════════════════════════════════════════════

def get_connection():

    return mysql.connector.connect(**DB_CONFIG)


def load_database_features():

    conn = get_connection()

    cur = conn.cursor(dictionary=True)

    cur.execute("""
        SELECT

            v.id            AS video_id,
            v.filename      AS filename,

            fr.id           AS frame_id,
            fr.frame_index  AS frame_index,

            fe.feature_type AS feature_type,
            fe.vector_path  AS vector_path

        FROM features fe

        JOIN frames fr
            ON fe.frame_id = fr.id

        JOIN videos v
            ON fr.video_id = v.id

        ORDER BY
            v.id,
            fr.frame_index
    """)

    rows = cur.fetchall()

    cur.close()
    conn.close()

    database = defaultdict(
        lambda: defaultdict(dict)
    )

    filenames = {}

    for row in rows:

        try:

            vector = np.load(
                row["vector_path"]
            ).astype(np.float32)

            vector /= (
                np.linalg.norm(vector)
                + 1e-9
            )

            vid = row["video_id"]

            frame_idx = row["frame_index"]

            feat = row["feature_type"]

            database[vid][frame_idx][feat] = vector

            filenames[vid] = row["filename"]

        except:
            pass

    return database, filenames


# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════

def normalize_vector(vec):

    vec = vec.astype(np.float32)

    return vec / (
        np.linalg.norm(vec)
        + 1e-9
    )


def blur_score(gray):

    return cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()


def brightness(gray):

    return gray.mean()


# ══════════════════════════════════════════════════════════════
# FEATURES
# ══════════════════════════════════════════════════════════════

def extract_hsv_histogram(
        image,
        bins=(6, 4, 4)):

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

    hist = cv2.normalize(
        hist,
        hist
    )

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

    hist /= (
        hist.sum()
        + 1e-6
    )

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
        / 255.0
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

        cv2.THRESH_BINARY
        + cv2.THRESH_OTSU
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
        • Mean      – moment bậc 1
        • Std       – moment bậc 2
        • Skewness  – moment bậc 3 (giữ dấu)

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

    hist /= (
        hist.sum()
        + 1e-6
    )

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
# QUERY VIDEO
# ══════════════════════════════════════════════════════════════

def sample_query_frames(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        raise Exception(
            f"Cannot open: {video_path}"
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    ) or 25.0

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

    frames = []

    idx = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        if (
            start_frame <= idx <= end_frame
            and
            idx % interval == 0
        ):

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            if blur_score(gray) < BLUR_THRESHOLD:

                idx += 1
                continue

            if brightness(gray) < DARK_THRESHOLD:

                idx += 1
                continue

            # YOLO segmentation
            foreground = extract_foreground(
                frame
            )

            foreground = cv2.resize(
                foreground,
                RESIZE_DIM
            )

            frames.append(foreground)

            if len(frames) >= MAX_FRAMES:
                break

        idx += 1

    cap.release()

    return frames


# ══════════════════════════════════════════════════════════════
# QUERY FEATURES
# ══════════════════════════════════════════════════════════════

def extract_query_features(frames):

    query_features = []

    prev_frame = None

    for frame in frames:

        feats = {

            "hsv_histogram":
                extract_hsv_histogram(frame),

            "lbp_histogram":
                extract_lbp_histogram(frame),

            "edge_density":
                extract_edge_density(frame),

            "hu_moments":
                extract_hu_moments(frame),

            "color_moments":
                extract_color_moments(frame)
        }

        if prev_frame is not None:

            feats["optical_flow"] = (
                extract_optical_flow(
                    prev_frame,
                    frame
                )
            )

        prev_frame = frame

        query_features.append(feats)

    return query_features


# ══════════════════════════════════════════════════════════════
# SIMILARITY
# ══════════════════════════════════════════════════════════════

def cosine_similarity(a, b):

    return float(np.dot(a, b))


def compare_frames(
        query_feats,
        db_feats):

    total_score = 0.0

    total_weight = 0.0

    for feat_type, weight in FEATURE_WEIGHTS.items():

        if feat_type not in query_feats:
            continue

        if feat_type not in db_feats:
            continue

        sim = cosine_similarity(

            query_feats[feat_type],

            db_feats[feat_type]
        )

        total_score += sim * weight

        total_weight += weight

    if total_weight == 0:

        return 0.0

    return total_score / total_weight


# ══════════════════════════════════════════════════════════════
# SEARCH
# ══════════════════════════════════════════════════════════════

def search(
        query_video,
        top_k=TOP_K):

    print(
        f"\n🔍 Query: "
        f"{os.path.basename(query_video)}"
    )

    print("📦 Loading database...")

    t0 = time.perf_counter()

    database, filenames = (
        load_database_features()
    )

    print(
        f"✅ Loaded {len(database)} videos "
        f"in {time.perf_counter()-t0:.2f}s"
    )

    print("🎞 Sampling query frames...")

    query_frames = sample_query_frames(
        query_video
    )

    print(
        f"✅ Query frames: {len(query_frames)}"
    )

    print("⚙ Extracting query features...")

    query_features = extract_query_features(
        query_frames
    )

    print("🔍 Computing similarities...")

    results = []

    for video_id, db_frames in database.items():

        # Convert to chronological list of frame feature dicts
        db_video = [db_frames[idx] for idx in sorted(db_frames.keys())]

        if len(query_features) == 0 or len(db_video) == 0:
            continue

        try:
            # We use float index arrays as input for fastdtw
            x_indices = np.arange(len(query_features), dtype=float).reshape(-1, 1)
            y_indices = np.arange(len(db_video), dtype=float).reshape(-1, 1)

            # Custom distance function using closure to get query and database frames
            def frame_dist(i_arr, j_arr):
                i = int(i_arr[0])
                j = int(j_arr[0])
                return 1.0 - compare_frames(query_features[i], db_video[j])

            dist, path = fastdtw(x_indices, y_indices, dist=frame_dist)
            
            # Normalization by path length
            norm_dist = dist / len(path)
            
            # Final similarity score
            final_score = 1.0 - norm_dist

        except Exception as e:
            print(f"⚠️ Error computing DTW for video {video_id}: {e}")
            final_score = 0.0

        results.append({

            "video_id": video_id,

            "filename": filenames[video_id],

            "score": float(final_score)
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    print(f"\n{'═'*70}")
    print(f"🏆 TOP {top_k} RESULTS")
    print(f"{'═'*70}")

    for i, r in enumerate(
            results[:top_k],
            start=1):

        score = r["score"]

        bar = "█" * int(score * 40)

        print(
            f"{i:2d}. "
            f"{score:.4f} "
            f"{bar:<40} "
            f"{r['filename']}"
        )

    print(f"{'═'*70}")

    return results[:top_k]


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print(
            "\nUsage:\n"
            "python 03_search.py query.mp4 [top_k]\n"
        )

        sys.exit(0)

    query_video = sys.argv[1]

    top_k = (
        int(sys.argv[2])
        if len(sys.argv) >= 3
        else TOP_K
    )

    if not os.path.exists(query_video):

        print(
            f"❌ File not found:\n"
            f"{query_video}"
        )

        sys.exit(1)

    t0 = time.perf_counter()

    search(
        query_video,
        top_k
    )

    print(
        f"\n⏱ Total time: "
        f"{time.perf_counter()-t0:.2f}s"
    )