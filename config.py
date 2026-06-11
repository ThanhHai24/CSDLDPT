"""
config.py — Cấu hình chung cho toàn bộ pipeline
Chỉnh sửa file này, các script khác đều import từ đây.
"""
import os

# ── Thư mục ────────────────────────────────────────────────────────────────
VIDEO_DIR      = "data/videos"       # thư mục chứa video gốc
FRAMES_DIR     = "db/frames"         # frames sau khi sample: db/frames/<video_id>/
VECTOR_DIR     = "db/vectors"        # feature vectors .npy
PIPELINE_VIS_DIR = "db/pipeline_vis" # ảnh minh họa pipeline (1 frame/video)

# ── Tham số lấy mẫu frames ────────────────────────────────────────────────
SAMPLE_FPS  = 1          # số frames lấy mỗi giây
MAX_FRAMES  = 60         # giới hạn tối đa frames/video
RESIZE_DIM  = (224, 224) # kích thước resize mỗi frame
FRAME_EXT   = ".jpg"     # định dạng lưu frame
FRAME_QUALITY = 95       # chất lượng JPEG (0–100)

# ── CPU / Multiprocessing ─────────────────────────────────────────────────
# i7-14600k: 20 logical threads — để 2 cho OS/MySQL = 18 workers
NUM_WORKERS           = min(18, os.cpu_count() or 8)
CV_THREADS_PER_WORKER = 2    # OpenCV threads mỗi worker process
DB_BATCH_SIZE         = 20   # số video flush 1 lần vào MySQL

# ── U2Net ─────────────────────────────────────────────────────────────────
U2NET_MODEL_PATH = "models/u2net.pth"
U2NET_BATCH_SIZE = 8      # frames inference 1 lần trên GPU
U2NET_INPUT_SIZE = 320    # input resolution cố định của U2Net
MIN_FG_RATIO     = 0.05   # fallback: nếu mask < 5% → dùng toàn frame

# ── MySQL ─────────────────────────────────────────────────────────────────
DB_CONFIG = {
    "host":            "localhost",
    "port":            3306,
    "user":            "root",           # ← đổi thành user của bạn
    "password":        "Thanhhai2004@",  # ← đổi thành password của bạn
    "database":        "video_db",
    "connect_timeout": 10,
}

# ── Lưu ảnh minh họa pipeline ─────────────────────────────────────────────
SAVE_PIPELINE_VIS = True   # False để tắt, tiết kiệm thời gian

# ── Tạo thư mục khi import ────────────────────────────────────────────────
for _d in (FRAMES_DIR, VECTOR_DIR, PIPELINE_VIS_DIR, "db", "models"):
    os.makedirs(_d, exist_ok=True)