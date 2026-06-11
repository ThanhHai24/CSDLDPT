import os
import numpy as np
import matplotlib.pyplot as plt
import mysql.connector
from sklearn.manifold import TSNE

# --- CONFIG ---
VECTOR_DIR = "db/vectors"
DB_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "Thanhhai2004@",
    "database": "video_db"
}

def get_labels():
    """Lấy nhãn loài động vật từ database để tô màu t-SNE"""
    mapping = {}
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT f.id, v.category FROM frames f JOIN videos v ON f.video_id = v.id")
        for row in cur.fetchall():
            mapping[str(row['id'])] = row['category']
        conn.close()
    except:
        print("⚠️ Không kết nối được MySQL. t-SNE sẽ hiển thị đơn màu.")
    return mapping

def load_feature(suffix):
    """Load tất cả file .npy theo loại đặc trưng"""
    vectors = []
    ids = []
    for f in os.listdir(VECTOR_DIR):
        if suffix in f and f.endswith(".npy"):
            vec = np.load(os.path.join(VECTOR_DIR, f))
            vectors.append(vec.flatten())
            ids.append(f.split('_')[0])
    return np.array(vectors), ids

def visualize_distribution():
    # 1. HSV & Color Moments (Màu sắc)
    hsv_vecs, _ = load_feature("hsv_histogram")
    moment_vecs, _ = load_feature("color_moments")
    
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), num="Color Features - Nhóm 14")
    if len(hsv_vecs) > 0:
        ax1.plot(hsv_vecs[0], color='purple')
        ax1.set_title("HSV Histogram (96D) - Mẫu đầu tiên")
    if len(moment_vecs) > 0:
        ax2.bar(range(9), moment_vecs[0], color='teal')
        ax2.set_title("Color Moments (9D) - Mẫu đầu tiên")

    # 2. LBP & Edge & Hu (Kết cấu & Hình dạng)
    lbp_vecs, _ = load_feature("lbp_histogram")
    edge_vecs, _ = load_feature("edge_density")
    hu_vecs, _ = load_feature("hu_moments")

    fig2, (ax3, ax4, ax5) = plt.subplots(1, 3, figsize=(18, 5), num="Texture & Shape - Nhóm 14")
    if len(lbp_vecs) > 0:
        ax3.plot(lbp_vecs[0], color='green')
        ax3.set_title("LBP Histogram (64D)")
    if len(edge_vecs) > 0:
        ax4.bar(range(16), edge_vecs[0], color='orange')
        ax4.set_title("Edge Density (16D Grid)")
    if len(hu_vecs) > 0:
        ax5.stem(range(7), hu_vecs[0])
        ax5.set_title("Hu Moments (7D Invariant)")

    # 3. Optical Flow (Chuyển động)
    flow_vecs, _ = load_feature("optical_flow")
    if len(flow_vecs) > 0:
        plt.figure("Motion Feature - Nhóm 14", figsize=(8, 5))
        plt.plot(flow_vecs[0], marker='o', color='dodgerblue')
        plt.title("Optical Flow Vector (18D: 16 bins + 2 stats)")

    # 4. t-SNE Clustering (Toàn bộ CSDL)
    label_map = get_labels()
    if len(hsv_vecs) > 5:
        categories = [label_map.get(i, "Unknown") for i in _] # Dùng IDs của HSV
        tsne = TSNE(n_components=2, random_state=42)
        vis = tsne.fit_transform(hsv_vecs)
        
        plt.figure("t-SNE Global Clustering - Nhóm 14", figsize=(10, 7))
        for cat in np.unique(categories):
            idx = [i for i, c in enumerate(categories) if c == cat]
            plt.scatter(vis[idx, 0], vis[idx, 1], label=cat, alpha=0.7, s=40)
        plt.legend(title="Loài vật")
        plt.title("Phân cụm t-SNE dựa trên dữ liệu .npy sẵn có")

    plt.show()

if __name__ == "__main__":
    visualize_distribution()