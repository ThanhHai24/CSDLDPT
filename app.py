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

                "filename":
                    raw_path,

                "duration":
                    float(row.get("duration") or 0.0),

                "width":
                    int(row.get("width") or 0),

                "height":
                    int(row.get("height") or 0),

                "topic":
                    category,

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

        # =================================================
        # PIPELINE VISUALIZATION
        # =================================================
        from visualization import get_detailed_features, create_detailed_dashboard
        
        vis_filename = f"vis_{uuid.uuid4()}.png"
        vis_path = os.path.join(app.config["UPLOAD_FOLDER"], vis_filename)
        
        try:
            feat_data = get_detailed_features(filepath)
            if feat_data is not None:
                create_detailed_dashboard(feat_data, vis_path)
            else:
                vis_filename = None
        except Exception as vis_err:
            print(f"⚠️ Error generating visualization: {vis_err}")
            vis_filename = None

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
                    f"{video_info.get('duration',0):.1f}s"
            })

        cur.close()
        conn.close()

        return jsonify({
            "results": formatted,
            "vis_url": f"/get-vis/{vis_filename}" if vis_filename else "/detailed_viz_group14.png"
        })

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
# VISUALIZATION STREAM
# =========================================================

@app.route("/detailed_viz_group14.png")
def get_default_vis():

    return send_from_directory(
        BASE_DIR,
        "detailed_viz_group14.png"
    )


@app.route("/get-vis/<filename>")
def get_vis(filename):

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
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