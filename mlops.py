
import os
import time
import glob
import mlflow
import cv2

# Local MLflow store inside the project folder
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("video_summarization")

# Import your existing functions
from VIDEO import Recognition
from LIVE import LiveRecognition

def _video_stats(path):
    if not os.path.exists(path):
        return {}
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {}
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    duration = frames / fps if fps else 0.0
    return {"fps": fps, "frames": frames, "width": width, "height": height, "duration_sec": duration}

def _log_some_images(dir_path, artifact_path):
    # Log up to 12 images to keep runs small
    if not os.path.isdir(dir_path):
        return 0
    imgs = sorted(glob.glob(os.path.join(dir_path, "*")))[:12]
    for p in imgs:
        try:
            mlflow.log_artifact(p, artifact_path=artifact_path)
        except Exception:
            pass
    return len(imgs)

def track_video_recognition(source: str, query: str):
    """
    Wraps VIDEO.Recognition() with MLflow tracking.
    Logs:
      - params: source, query
      - metrics: input/output video stats, number of unique/common frames, elapsed time
      - artifacts: input & output videos (if small), and a handful of unique/common frames
    """
    start = time.time()
    input_path = os.path.join("static", "inputvideo", source)
    output_path = os.path.join("static", "outputvideo", source)
    unique_dir = os.path.join("static", "unique")
    common_dir = os.path.join("static", "common")

    with mlflow.start_run(run_name=f"video:{source}|{query}"):
        mlflow.set_tag("task", "video_summarization")
        mlflow.log_param("mode", "offline_video")
        mlflow.log_param("query", query)
        mlflow.log_param("source_video", source)

        # Pre-run stats (optional)
        in_stats_before = _video_stats(input_path)
        for k,v in in_stats_before.items():
            mlflow.log_metric(f"input_{k}", float(v) if isinstance(v,(int,float)) else 0.0)

        # Run the user's pipeline
        Recognition(source, query)

        # Post-run logging
        elapsed = time.time() - start
        mlflow.log_metric("elapsed_sec", elapsed)

        # Output video stats
        out_stats = _video_stats(output_path)
        for k,v in out_stats.items():
            mlflow.log_metric(f"output_{k}", float(v) if isinstance(v,(int,float)) else 0.0)

        # Frame counts created by your pipeline
        unique_count = len(os.listdir(unique_dir)) if os.path.isdir(unique_dir) else 0
        common_count = len(os.listdir(common_dir)) if os.path.isdir(common_dir) else 0
        mlflow.log_metric("unique_frames", unique_count)
        mlflow.log_metric("common_frames", common_count)

        # Log a handful of sample frames as artifacts
        _log_some_images(unique_dir, "frames_unique")
        _log_some_images(common_dir, "frames_common")

        # Try to log videos (skip if too large or missing)
        try:
            if os.path.exists(input_path) and os.path.getsize(input_path) < 50 * 1024 * 1024:
                mlflow.log_artifact(input_path, artifact_path="videos")
        except Exception:
            pass
        try:
            if os.path.exists(output_path) and os.path.getsize(output_path) < 100 * 1024 * 1024:
                mlflow.log_artifact(output_path, artifact_path="videos")
        except Exception:
            pass

def track_live_recognition(query: str):
    """
    Wraps LIVE.LiveRecognition() with MLflow tracking.
    By default your code writes output to static/outputvideo/1.mp4.
    """
    start = time.time()
    output_path = os.path.join("static", "outputvideo", "1.mp4")
    unique_dir = os.path.join("static", "unique")
    common_dir = os.path.join("static", "common")

    with mlflow.start_run(run_name=f"live:{query}"):
        mlflow.set_tag("task", "video_summarization")
        mlflow.log_param("mode", "live_camera")
        mlflow.log_param("query", query)

        # Run the user's pipeline
        LiveRecognition(query)

        # Post-run logging
        elapsed = time.time() - start
        mlflow.log_metric("elapsed_sec", elapsed)

        # Output video stats
        out_stats = _video_stats(output_path)
        for k,v in out_stats.items():
            mlflow.log_metric(f"output_{k}", float(v) if isinstance(v,(int,float)) else 0.0)

        # Frame counts
        unique_count = len(os.listdir(unique_dir)) if os.path.isdir(unique_dir) else 0
        common_count = len(os.listdir(common_dir)) if os.path.isdir(common_dir) else 0
        mlflow.log_metric("unique_frames", unique_count)
        mlflow.log_metric("common_frames", common_count)

        # Log a handful of sample frames as artifacts
        _log_some_images(unique_dir, "frames_unique")
        _log_some_images(common_dir, "frames_common")

        # Try to log the output video
        try:
            if os.path.exists(output_path) and os.path.getsize(output_path) < 100 * 1024 * 1024:
                mlflow.log_artifact(output_path, artifact_path="videos")
        except Exception:
            pass
