import os
import cv2
import ffmpeg
import requests
import uuid
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

# =========================
# CONFIG
# =========================
API_KEY = "YOUR_PEXELS_API_KEY"

HEADERS = {"Authorization": API_KEY}

DATA_DIR = "data/videos"

CLASSES = {
    # "dog": "dog",
    # "cat": "cat",
    # "elephant": "elephant",
    # "horse": "horse",
    "duck": "duck",
    "rabbit": "rabbit"
}

TARGET_PER_CLASS = 170

DOWNLOAD_WORKERS = 10   # 🔥 tăng tốc crawl
PROCESS_WORKERS = 4      # CPU nhẹ

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs("temp", exist_ok=True)

counters = defaultdict(int)


# =========================
# SEARCH
# =========================
def search_videos(query, page=1):
    url = "https://api.pexels.com/videos/search"
    params = {"query": query, "per_page": 80, "page": page}

    r = requests.get(url, headers=HEADERS, params=params)

    if r.status_code != 200:
        return []

    return r.json().get("videos", [])


# =========================
# GET VIDEO URL
# =========================
def get_url(video):
    try:
        files = sorted(video["video_files"], key=lambda x: x["width"])
        return files[len(files)//2]["link"]
    except:
        return None


# =========================
# DOWNLOAD
# =========================
def download(url):
    try:
        path = f"temp/{uuid.uuid4()}.mp4"
        r = requests.get(url, stream=True, timeout=30)

        with open(path, "wb") as f:
            for chunk in r.iter_content(1024 * 1024):
                f.write(chunk)

        return path
    except:
        return None


# =========================
# DURATION
# =========================
def duration(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if fps == 0:
        return 0
    return frames / fps


# =========================
# CUT
# =========================
def cut(inp, out):
    (
        ffmpeg
        .input(inp, t=60)
        .output(out, vcodec="libx264", acodec="aac")
        .overwrite_output()
        .run(quiet=True)
    )


# =========================
# PROCESS
# =========================
def process(tmp_path, cls):
    try:
        d = duration(tmp_path)

        if d < 10:
            os.remove(tmp_path)
            return None

        counters[cls] += 1
        name = f"{cls}_{counters[cls]:03d}.mp4"

        out = os.path.join(DATA_DIR, cls, name)
        os.makedirs(os.path.dirname(out), exist_ok=True)

        if d > 60:
            cut(tmp_path, out)
            os.remove(tmp_path)
        else:
            os.rename(tmp_path, out)

        return out

    except:
        return None


# =========================
# PIPELINE
# =========================
def pipeline(video, cls):
    url = get_url(video)
    if not url:
        return None

    tmp = download(url)
    if not tmp:
        return None

    return process(tmp, cls)


# =========================
# CRAWL CLASS PARALLEL
# =========================
def crawl_class(cls, query):
    print(f"\n========== {cls} ==========")

    page = 1
    futures = []

    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as executor:

        while counters[cls] < TARGET_PER_CLASS:

            videos = search_videos(query, page)
            page += 1

            if not videos:
                break

            for v in videos:
                if counters[cls] >= TARGET_PER_CLASS:
                    break

                futures.append(executor.submit(pipeline, v, cls))

            for f in tqdm(as_completed(futures), total=len(futures)):
                res = f.result()
                if res:
                    print(f"[{cls}] {counters[cls]} -> {res}")

                if counters[cls] >= TARGET_PER_CLASS:
                    break

    print(f"\n[DONE] {cls}: {counters[cls]}")


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    for cls, query in CLASSES.items():
        crawl_class(cls, query)