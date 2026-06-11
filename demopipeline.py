import cv2
import numpy as np
import onnxruntime as ort
import os
from extract_features_u2 import sample_frames

class U2NetSeparator:
    def __init__(self, model_path="u2net.onnx"):
        # Tối ưu cho i7-14600k bằng cách tận dụng số luồng lớn
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 4 
        self.session = ort.InferenceSession(model_path, sess_options)
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, frame):
        # 1. Pre-process: Resize về 320x320
        h, w = frame.shape[:2]
        img = cv2.resize(frame, (320, 320), interpolation=cv2.INTER_AREA)
        
        # Chuyển sang float32 và chuẩn hóa về [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # Chuẩn hóa theo chuẩn ImageNet (U2-Net yêu cầu)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std
        
        # Chuyển từ HWC (Cao, Rộng, Kênh) sang NCHW (1, Kênh, Cao, Rộng)
        img = img.transpose((2, 0, 1)) # Đưa kênh màu lên đầu
        img = np.expand_dims(img, axis=0) # Thêm dimension cho Batch size (N=1)

        # 2. Inference: Đảm bảo dữ liệu đầu vào là float32
        result = self.session.run(None, {self.input_name: img})
        
        # Lấy kết quả từ node đầu ra đầu tiên
        mask = result[0][0][0] 

        # 3. Post-process: Đưa về dải [0, 1] và resize lại kích thước gốc
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LANCZOS4)
        
        return mask

def run_u2net_demo(video_path="sample.mp4"):
    output_dir = "demo_u2net_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Khởi tạo model (đảm bảo file u2net.onnx ở cùng thư mục)
    if not os.path.exists("u2net.onnx"):
        print("Vui lòng tải u2net.onnx trước!")
        return

    u2net = U2NetSeparator("u2net.onnx")
    frames, meta = sample_frames(video_path)
    mid_idx = len(frames) // 2
    sample_frame = frames[mid_idx]

    # Thực hiện tách nền
    mask = u2net.predict(sample_frame)
    
    # Lưu kết quả
    cv2.imwrite(f"{output_dir}/01_original.jpg", sample_frame)
    cv2.imwrite(f"{output_dir}/02_u2net_mask.jpg", (mask * 255).astype(np.uint8))
    
    # Áp mask vào ảnh gốc
    masked_img = (sample_frame * mask[..., np.newaxis]).astype(np.uint8)
    cv2.imwrite(f"{output_dir}/03_u2net_result.jpg", masked_img)

    print(f"✅ Đã lưu kết quả U2-Net vào {output_dir}")

if __name__ == "__main__":
    run_u2net_demo()