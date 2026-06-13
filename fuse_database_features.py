import os
import numpy as np
import mysql.connector
from tqdm import tqdm
from collections import defaultdict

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

def fuse_features(features_dict):
    fused_parts = []
    
    # hsv_histogram: 96
    hsv = features_dict.get("hsv_histogram")
    if hsv is None:
        hsv = np.zeros(96, dtype=np.float32)
    fused_parts.append(hsv * np.sqrt(0.15))
    
    # lbp_histogram: 64
    lbp = features_dict.get("lbp_histogram")
    if lbp is None:
        lbp = np.zeros(64, dtype=np.float32)
    fused_parts.append(lbp * np.sqrt(0.25))
    
    # edge_density: 16
    edge = features_dict.get("edge_density")
    if edge is None:
        edge = np.zeros(16, dtype=np.float32)
    fused_parts.append(edge * np.sqrt(0.10))
    
    # hu_moments: 7
    hu = features_dict.get("hu_moments")
    if hu is None:
        hu = np.zeros(7, dtype=np.float32)
    fused_parts.append(hu * np.sqrt(0.10))
    
    # color_moments: 9
    color = features_dict.get("color_moments")
    if color is None:
        color = np.zeros(9, dtype=np.float32)
    fused_parts.append(color * np.sqrt(0.10))
    
    # optical_flow: 20
    flow = features_dict.get("optical_flow")
    if flow is None:
        flow = np.zeros(20, dtype=np.float32)
    fused_parts.append(flow * np.sqrt(0.30))
    
    fused_vector = np.concatenate(fused_parts).astype(np.float32)
    
    norm = np.linalg.norm(fused_vector)
    if norm > 1e-9:
        fused_vector /= norm
        
    return fused_vector

def migrate():
    conn = mysql.connector.connect(**DB_CONFIG)
    cur = conn.cursor(dictionary=True)
    
    print("Fetching all features from database...")
    cur.execute("SELECT frame_id, feature_type, vector_path FROM features")
    all_features = cur.fetchall()
    print(f"Loaded {len(all_features)} feature records.")
    
    # Group by frame_id
    frame_features = defaultdict(dict)
    for row in all_features:
        frame_features[row["frame_id"]][row["feature_type"]] = row["vector_path"]
        
    print(f"Total unique frames: {len(frame_features)}")
    
    # Create vectors dir if not exists
    os.makedirs("db/vectors", exist_ok=True)
    
    fused_records = []
    files_to_delete = []
    
    print("Fusing features for each frame...")
    for frame_id, paths_dict in tqdm(frame_features.items()):
        features_dict = {}
        for feat_name, path in paths_dict.items():
            if os.path.exists(path):
                try:
                    vec = np.load(path)
                    features_dict[feat_name] = vec
                    files_to_delete.append(path)
                except Exception as e:
                    print(f"Error loading {path}: {e}")
        
        fused_vector = fuse_features(features_dict)
        
        # Save fused vector
        fused_filename = f"{frame_id}_fused.npy"
        fused_path = os.path.join("db/vectors", fused_filename)
        np.save(fused_path, fused_vector)
        
        fused_records.append((frame_id, 'fused', fused_path, len(fused_vector)))
        
    print("Updating database...")
    # Disable foreign key checks temporarily to allow truncating features table safely
    cur.execute("SET FOREIGN_KEY_CHECKS = 0")
    conn.commit()
    
    print("Clearing old features from DB...")
    cur.execute("TRUNCATE TABLE features")
    conn.commit()
    
    print("Inserting fused features into DB...")
    batch_size = 500
    for i in range(0, len(fused_records), batch_size):
        batch = fused_records[i:i+batch_size]
        cur.executemany("""
            INSERT INTO features (frame_id, feature_type, vector_path, vector_dim)
            VALUES (%s, %s, %s, %s)
        """, batch)
        conn.commit()
        
    cur.execute("SET FOREIGN_KEY_CHECKS = 1")
    conn.commit()
    
    cur.close()
    conn.close()
    
    # Clean up old npy files
    print("Deleting old individual feature files...")
    deleted_count = 0
    for path in files_to_delete:
        if os.path.exists(path):
            try:
                os.remove(path)
                deleted_count += 1
            except Exception as e:
                pass
    print(f"Deleted {deleted_count} old .npy files.")
    print("Migration complete!")

if __name__ == "__main__":
    migrate()
