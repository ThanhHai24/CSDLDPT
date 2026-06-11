import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from ultralytics import YOLO
from skimage.feature import local_binary_pattern
import matplotlib.cm as cm

# --- CONFIG (Giữ nguyên như hệ thống của bạn) ---
YOLO_MODEL = "yolov8m-seg.pt"
RESIZE_DIM = (224, 224)
FLOW_BINS = 16
DEVICE = 'cpu' # Chuyển sang '0' nếu dùng GPU

# Load YOLO model once
print("🧠 Loading YOLO model...")
model = YOLO(YOLO_MODEL)

def extract_foreground_and_mask(frame):
    H, W = frame.shape[:2]
    results = model.predict(frame, conf=0.25, verbose=False, device=DEVICE)
    mask = np.zeros((H, W), dtype=np.uint8)
    foreground = frame.copy()
    
    if results[0].masks is not None:
        m = results[0].masks.data[0].cpu().numpy()
        mask = cv2.resize(m, (W, H))
        # Morphological clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = (mask > 0.4).astype(np.uint8) # Ngưỡng mặt nạ
        foreground = cv2.bitwise_and(frame, frame, mask=mask)
        
    return foreground, mask

def get_detailed_features(video_path):
    print(f"🎬 Processing video for detailed viz: {video_path}")
    cap = cv2.VideoCapture(video_path)
    ret1, frame1 = cap.read()
    ret2, frame2 = cap.read()
    cap.release()

    if not ret1 or not ret2: return None

    # A. Preprocessing & Segmentation
    fg1, mask1 = extract_foreground_and_mask(frame1)
    fg_resized = cv2.resize(fg1, RESIZE_DIM)
    
    # B. Detailed Feature Extraction
    
    # 1. Color: Detailed 3D HSV (Discretized space illustration)
    # Báo cáo: 96 bins = 6H x 4S x 4V
    hsv_resized = cv2.cvtColor(fg_resized, cv2.COLOR_BGR2HSV)
    h_bin, s_bin, v_bin = 6, 4, 4
    # Ta tính histogram chi tiết từng kênh để vẽ
    hist_h = cv2.calcHist([hsv_resized], [0], None, [180], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv_resized], [1], None, [256], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv_resized], [2], None, [256], [0, 256]).flatten()

    # 2. Texture: Detailed LBP (Non-uniform)
    # Báo cáo: Radius=1, P=8, 64 bins
    gray_resized = cv2.cvtColor(fg_resized, cv2.COLOR_BGR2GRAY)
    radius, n_points = 1, 8
    lbp = local_binary_pattern(gray_resized, n_points, radius, method="default")
    hist_lbp, _ = np.histogram(lbp.ravel(), bins=64, range=(0, 64))
    hist_lbp = hist_lbp.astype("float") / (hist_lbp.sum() + 1e-7)

    # 3. Shape: Canny Edges with Grid Illustration
    edges = cv2.Canny(gray_resized, 50, 150)

    # 4. Shape: Hu Moments (Log Scale Comparison)
    # moments = cv2.moments(edges) # Hoặc dùng binary mask
    moments = cv2.moments((mask1*255).astype(np.uint8))
    hu = cv2.HuMoments(moments).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10) # Log scale

    # 5. Motion: Optical Flow Angle Weights Histogram
    prev_gray = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    # Báo cáo: FLOW_BINS = 16 (0-360 độ) weights by magnitude
    hist_flow, bins_edge = np.histogram(ang, bins=FLOW_BINS, range=(0, 2*np.pi), weights=mag)
    hist_flow = hist_flow.astype("float") / (hist_flow.sum() + 1e-7)
    flow_angles = (bins_edge[:-1] + bins_edge[1:]) / 2 # Lấy tâm của mỗi bin

    return {
        'frame1': frame1, 'mask1': mask1, 'fg1': fg1,
        'hsv_channels': (hist_h, hist_s, hist_v),
        'lbp_img': lbp, 'lbp_hist': hist_lbp,
        'edges': edges,
        'hu_log': hu_log,
        'flow_mag': mag, 'flow_hist': hist_flow, 'flow_angles': flow_angles
    }

def create_detailed_dashboard(data, output_path="detailed_viz_group14.png"):
    if data is None: return

    # Setup layout phức tạp hơn
    fig = plt.figure(figsize=(20, 14))
    plt.suptitle("NHÓM 14: CHI TIẾT VECTOR ĐẶC TRƯNG ĐA CHIỀU (FEATURE VECTORS DISSECTION)", 
                 fontsize=22, fontweight='bold', y=0.98)
    
    gs = gridspec.GridSpec(3, 4, figure=fig, height_ratios=[1, 1, 1.2])

    # HÀNG 1: PREPROCESSING (Chi tiết hơn)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(cv2.cvtColor(data['frame1'], cv2.COLOR_BGR2RGB))
    ax0.set_title("1a. Ảnh gốc (Original Frame)", fontweight='bold')
    ax0.axis('off')

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(data['mask1'], cmap='gray')
    ax1.set_title("1b. Phân đoạn đối tượng (YOLO Mask)", fontweight='bold')
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(cv2.cvtColor(data['fg1'], cv2.COLOR_BGR2RGB))
    ax2.set_title("1c. Foreground (Cắt theo Mask)", fontweight='bold')
    ax2.axis('off')

    # HÀNG 2: MÀU SẮC & KẾT CẤU (Dissection)
    # 2a. HSV Dissection
    ax3 = fig.add_subplot(gs[1, 0])
    h, s, v = data['hsv_channels']
    ax3.plot(h, color='red', alpha=0.7, label='Hue')
    ax3.plot(s, color='green', alpha=0.7, label='Sat')
    ax3.plot(v, color='blue', alpha=0.7, label='Val')
    ax3.set_title("2a. Chi tiết 3 kênh HSV", fontweight='bold')
    ax3.legend()
    ax3.set_ylabel("Tần suất Pixel")

    # 2b. LBP Image viz
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.imshow(data['lbp_img'], cmap='gray')
    ax4.set_title("2b. Bản đồ LBP (Texture Map)", fontweight='bold')
    ax4.axis('off')

    # 2c. LBP Histogram (64 bins)
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.bar(range(64), data['lbp_hist'], color='forestgreen', width=1)
    ax5.set_title("2c. LBP Histogram (64-dimensional Vector)", fontweight='bold')
    ax5.set_xlabel("Bin Index (Pattern Types)")

    # HÀNG 3: HÌNH DẠNG & CHUYỂN ĐỘNG
    # 3a. Edges with Grid
    ax6 = fig.add_subplot(gs[2, 0])
    edges_vis = cv2.cvtColor(data['edges'], cv2.COLOR_GRAY2BGR)
    h_e, w_e = data['edges'].shape
    for i in range(1, 4): # Vẽ lưới 4x4
        cv2.line(edges_vis, (0, i*h_e//4), (w_e, i*h_e//4), (0, 255, 0), 1)
        cv2.line(edges_vis, (i*w_e//4, 0), (i*w_e//4, h_e), (0, 255, 0), 1)
    ax6.imshow(edges_vis)
    ax6.set_title("3a. Cạnh (Grid for Edge Density)", fontweight='bold')
    ax6.axis('off')

    # 3b. Hu Moments (Stem plot)
    ax7 = fig.add_subplot(gs[2, 1])
    markerline, stemlines, _ = ax7.stem(range(1, 8), data['hu_log'], basefmt=" ")
    plt.setp(stemlines, 'color', 'darkviolet', 'linewidth', 2)
    plt.setp(markerline, 'color', 'darkviolet', 'markersize', 8)
    ax7.set_title("3b. Hu Moments (Log Scale)", fontweight='bold')
    ax7.set_xticks(range(1, 8))
    ax7.set_xticklabels(['h1','h2','h3','h4','h5','h6','h7'])
    ax7.set_ylabel("Giá trị (Log10)")

    # 3c. Optical Flow Magnitude
    ax8 = fig.add_subplot(gs[2, 2])
    ax8.imshow(data['flow_mag'], cmap=cm.viridis)
    ax8.set_title("4a. Chuyển động (Magnitude Map)", fontweight='bold')
    ax8.axis('off')

    # 4c. Optical Flow Polar Histogram (Detailed)
    ax9 = fig.add_subplot(gs[2, 3], polar=True)
    bars = ax9.bar(data['flow_angles'], data['flow_hist'], width=0.3, bottom=0.0, color='dodgerblue', alpha=0.8)
    ax9.set_title("4b. Chi tiết chuyển động (16D Direction)", fontweight='bold')
    ax9.set_theta_zero_location('N') # Bắc là 0 độ
    ax9.set_theta_direction(-1) # Theo chiều kim đồng hồ

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(output_path, dpi=300) # Xuất ảnh chất lượng cao cho báo cáo
    print(f"✅ Đã lưu Dashboard chi tiết tại: {output_path}")
    plt.show()

if __name__ == "__main__":
    import sys
    # Dùng video 'dog' để viz, hoặc nhận từ command line
    video_file = sys.argv[1] if len(sys.argv) > 1 else "db/vectors/Dog/d0a4c281-9b6a-4b9e-bd8c-9c60e7b8c7f2_optical_flow.npy"
    
    # Ở đây tôi đang viz dựa trên .mp4 (giả định file mp4 tồn tại)
    # Nếu chỉ viz từ .npy bạn cần viết hàm riêng, ở đây tôi viz toàn bộ pipeline
    if video_file.endswith('.npy'):
         print("❌ File này viz từ .mp4 để thể hiện toàn bộ pipeline.")
         # Giả lập 1 file mp4 để viz
         video_file = "sample.mp4"

    feat_data = get_detailed_features(video_file)
    create_detailed_dashboard(feat_data)