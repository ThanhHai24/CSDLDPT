import os
import uuid

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_from_directory
)

from werkzeug.utils import secure_filename


# =========================================================
# IMPORT SEARCH
# =========================================================

try:

    from search import (
        search,
        get_connection
    )

except ImportError as e:

    print(f"❌ Import Error: {e}")

    raise


# =========================================================
# APP
# =========================================================

app = Flask(__name__)


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

VIDEO_DIR = os.path.join(
    BASE_DIR,
    "data",
    "videos"
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "uploads"
)

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

app.config["UPLOAD_FOLDER"] = (
    UPLOAD_FOLDER
)


# =========================================================
# HOME
# =========================================================

@app.route("/")
def index():

    return render_template(
        "index.html"
    )


# =========================================================
# DATASET
# =========================================================

@app.route("/get-dataset")
def get_dataset():

    try:

        conn = get_connection()

        cur = conn.cursor(
            dictionary=True
        )

        cur.execute("""
            SELECT

                id,
                filename,
                category,
                duration,
                width,
                height

            FROM videos

            ORDER BY id DESC

            LIMIT 20
        """)

        rows = cur.fetchall()

        cur.close()
        conn.close()

        data = []

        for row in rows:

            raw_path = row["filename"]

            category = row.get(
                "category",
                "unknown"
            )

            data.append({

                "id":
                    row["id"],

                "title":
                    raw_path,

                "category":
                    category,

                "duration":
                    f"{row.get('duration', 0):.1f}s",

                "resolution":
                    f"{row.get('width',0)}x{row.get('height',0)}",

                "url":
                    f"/get-video/{category}/{raw_path}"
            })

        return jsonify(data)

    except Exception as e:

        print(e)

        return jsonify([])


# =========================================================
# SEARCH
# =========================================================

@app.route(
    "/search",
    methods=["POST"]
)
def handle_search():

    file = request.files.get("video")

    if file is None:

        return jsonify({
            "error": "No file uploaded"
        }), 400

    temp_name = (
        f"{uuid.uuid4()}_"
        f"{secure_filename(file.filename)}"
    )

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        temp_name
    )

    file.save(filepath)

    try:

        # =================================================
        # SEARCH
        # =================================================

        results = search(
            filepath,
            top_k=5
        )

        formatted = []

        # =================================================
        # FORMAT
        # =================================================

        conn = get_connection()

        cur = conn.cursor(
            dictionary=True
        )

        for r in results:

            video_id = r["video_id"]

            cur.execute("""
                SELECT
                    filepath,
                    category,
                    duration
                FROM videos
                WHERE id = %s
            """, (video_id,))

            video_info = cur.fetchone()

            if video_info is None:
                continue

            filepath_db = (
                video_info["filepath"]
                .replace("\\", "/")
            )

            clean_path = filepath_db.split(
                "data/videos/"
            )[-1]

            formatted.append({

                "id":
                    video_id,

                "title":
                    r["filename"],

                "url":
                    f"/get-video/{clean_path}",

                "similarity":
                    round(
                        float(r["score"]),
                        4
                    ),

                "duration":
                    f"{video_info.get('duration',0):.1f}s",

                # fake metrics cho radar chart
                "metrics": {

                    "Color":
                        round(
                            float(r["score"]) * 0.92,
                            4
                        ),

                    "Texture":
                        round(
                            float(r["score"]) * 0.88,
                            4
                        ),

                    "Motion":
                        round(
                            float(r["score"]) * 1.05,
                            4
                        ),

                    "Edge":
                        round(
                            float(r["score"]) * 0.81,
                            4
                        ),

                    "Shape":
                        round(
                            float(r["score"]) * 0.95,
                            4
                        )
                }
            })

        cur.close()
        conn.close()

        return jsonify(formatted)

    except Exception as e:

        print(e)

        return jsonify({
            "error": str(e)
        }), 500

    finally:

        if os.path.exists(filepath):

            os.remove(filepath)


# =========================================================
# VIDEO STREAM
# =========================================================

@app.route(
    "/get-video/<path:filename>"
)
def get_video(filename):

    return send_from_directory(
        VIDEO_DIR,
        filename
    )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    app.run(
        debug=True,
        port=5000
    )