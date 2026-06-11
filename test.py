import mysql.connector
import numpy as np
import os
from pprint import pprint

# =========================
# CONFIG DATABASE
# =========================
DB_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "Thanhhai2004@",
    "database": "video_db"
}


# =========================
# HIỂN THỊ THÔNG TIN VIDEO
# =========================
def show_video_info(video_id=None, filename=None):

    conn = mysql.connector.connect(**DB_CONFIG)
    cur = conn.cursor(dictionary=True)

    # =========================================
    # TÌM VIDEO
    # =========================================
    if video_id is not None:
        cur.execute(
            "SELECT * FROM videos WHERE id=%s",
            (video_id,)
        )

    elif filename is not None:
        cur.execute(
            "SELECT * FROM videos WHERE filename=%s",
            (filename,)
        )

    else:
        print("❌ Phải nhập video_id hoặc filename")
        return

    video = cur.fetchone()

    if not video:
        print("❌ Không tìm thấy video")
        return

    # =========================================
    # HIỂN THỊ METADATA
    # =========================================
    print("\n" + "=" * 70)
    print("VIDEO INFORMATION")
    print("=" * 70)

    for k, v in video.items():
        print(f"{k:15s}: {v}")

    # =========================================
    # LẤY FEATURES
    # =========================================
    cur.execute("""
        SELECT *
        FROM features
        WHERE video_id=%s
        ORDER BY id
    """, (video["id"],))

    features = cur.fetchall()

    print("\n" + "=" * 70)
    print("FEATURE VECTORS")
    print("=" * 70)

    for feat in features:

        print(f"\n[{feat['feature_type'].upper()}]")
        print("-" * 50)

        print(f"Feature ID      : {feat['id']}")
        print(f"Vector Path     : {feat['vector_path']}")
        print(f"Vector Dimension: {feat['vector_dim']}")
        print(f"Extraction Time : {feat['extraction_time']} s")

        # =====================================
        # LOAD VECTOR
        # =====================================
        path = feat["vector_path"]

        if os.path.exists(path):

            vec = np.load(path)

            print(f"\nVector Shape    : {vec.shape}")
            print(f"Vector Type     : {vec.dtype}")

            print(f"\nMin Value       : {vec.min():.6f}")
            print(f"Max Value       : {vec.max():.6f}")
            print(f"Mean Value      : {vec.mean():.6f}")
            print(f"Std Value       : {vec.std():.6f}")

            print("\nFirst 20 values:")
            print(vec[:20])

        else:
            print("❌ Không tìm thấy file vector")

    # =========================================
    # TỔNG KẾT
    # =========================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    total_dim = sum(f["vector_dim"] for f in features)

    print(f"Total Features : {len(features)}")
    print(f"Total Dimension: {total_dim}")

    cur.close()
    conn.close()


# =====================================================
# MAIN
# =====================================================
if __name__ == "__main__":

    # Cách 1: tìm theo ID
    show_video_info(video_id=1)

    # Cách 2: tìm theo filename
    # show_video_info(filename="dog_001.mp4")