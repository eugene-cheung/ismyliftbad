from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import abort, jsonify, request, send_file
from werkzeug.utils import secure_filename

from ml.dataset import resample_time
from ml.model import SquatSTGCN, load_adj_for_inference, model_input_from_numpy
from server.config import Config
from server.extensions import db
from server.models import Annotation, Video
from squatcv.graph import EDGES, MEDIAPIPE_INDICES, NUM_NODES
from squatcv.labels import LABEL_KEYS
from squatcv.mediapipe_run import extract_pose_sequence, sequence_to_stgcn_array

_model: SquatSTGCN | None = None
_model_device = torch.device("cpu")


def _safe_data_path(rel: str) -> Path | None:
    rel = rel.replace("\\", "/").lstrip("/")
    if ".." in rel.split("/"):
        return None
    full = (Config.DATA_DIR / rel).resolve()
    try:
        full.relative_to(Config.DATA_DIR.resolve())
    except ValueError:
        return None
    return full


def _probe_video(path: Path) -> tuple[float, float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 30.0, 0.0, 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = n / fps if fps > 0 else 0.0
    cap.release()
    return fps, dur, n


def _load_checkpoint() -> dict:
    ckpt = Config.CHECKPOINT_PATH
    if not ckpt.is_file():
        return {}
    try:
        return torch.load(ckpt, map_location=_model_device, weights_only=False)
    except TypeError:
        return torch.load(ckpt, map_location=_model_device)


def _get_model() -> SquatSTGCN:
    global _model
    if _model is None:
        _model = SquatSTGCN().to(_model_device)
        data = _load_checkpoint()
        if data and "model" in data:
            _model.load_state_dict(data["model"], strict=True)
    _model.eval()
    return _model


def register_routes(app) -> None:
    @app.get("/api/health")
    def health():
        return jsonify({"ok": True})

    @app.get("/api/label-keys")
    def label_keys():
        return jsonify({"keys": LABEL_KEYS})

    @app.get("/api/videos")
    def list_videos():
        rows = Video.query.order_by(Video.id.desc()).all()
        return jsonify(
            [
                {
                    "id": v.id,
                    "relPath": v.rel_path,
                    "displayName": v.display_name,
                    "meet": v.meet,
                    "weightClass": v.weight_class,
                    "fps": v.fps,
                    "durationSec": v.duration_sec,
                    "frameCount": v.frame_count,
                }
                for v in rows
            ]
        )

    @app.post("/api/videos/register")
    def register_video():
        body = request.get_json(force=True, silent=True) or {}
        rel = body.get("relPath") or body.get("path")
        if not rel or not isinstance(rel, str):
            return jsonify({"error": "relPath required"}), 400
        path = _safe_data_path(rel)
        if path is None or not path.is_file():
            return jsonify({"error": "file not found under data/"}), 400
        rel_norm = str(path.relative_to(Config.DATA_DIR)).replace("\\", "/")
        fps, dur, n = _probe_video(path)
        name = body.get("displayName") or path.name
        meet = body.get("meet") or ""
        wc = body.get("weightClass") or ""
        existing = Video.query.filter_by(rel_path=rel_norm).first()
        if existing:
            return jsonify({"video": {"id": existing.id, "relPath": existing.rel_path}}), 200
        v = Video(
            rel_path=rel_norm,
            display_name=name,
            meet=meet,
            weight_class=wc,
            fps=fps,
            duration_sec=dur,
            frame_count=n,
        )
        db.session.add(v)
        db.session.commit()
        return jsonify({"video": {"id": v.id, "relPath": v.rel_path}}), 201

    @app.post("/api/videos/upload")
    def upload_video():
        f = request.files.get("file")
        if not f or not f.filename:
            return jsonify({"error": "file required"}), 400
        ext = Path(f.filename).suffix.lower() or ".mp4"
        if ext not in {".mp4", ".webm", ".mov", ".mkv"}:
            return jsonify({"error": "unsupported type"}), 400
        up = Config.DATA_DIR / "uploads"
        up.mkdir(parents=True, exist_ok=True)
        name = f"{uuid.uuid4().hex}{ext}"
        path = up / name
        f.save(str(path))
        rel_norm = f"uploads/{name}"
        fps, dur, n = _probe_video(path)
        v = Video(
            rel_path=rel_norm,
            display_name=secure_filename(f.filename) or name,
            meet=request.form.get("meet") or "",
            weight_class=request.form.get("weightClass") or "",
            fps=fps,
            duration_sec=dur,
            frame_count=n,
        )
        db.session.add(v)
        db.session.commit()
        return jsonify({"video": {"id": v.id, "relPath": v.rel_path}}), 201

    @app.get("/api/videos/<int:vid>/file")
    def video_file(vid: int):
        v = db.session.get(Video, vid)
        if not v:
            abort(404)
        path = _safe_data_path(v.rel_path)
        if path is None or not path.is_file():
            abort(404)
        return send_file(path, mimetype="video/mp4", as_attachment=False)

    @app.get("/api/annotations")
    def list_ann():
        q = request.args.get("videoId")
        if q:
            rows = Annotation.query.filter_by(video_id=int(q)).all()
        else:
            rows = Annotation.query.order_by(Annotation.id.desc()).limit(200).all()
        return jsonify([a.to_api() for a in rows])

    @app.post("/api/annotations")
    def create_ann():
        body = request.get_json(force=True, silent=True) or {}
        vid = body.get("videoId")
        if vid is None:
            return jsonify({"error": "videoId required"}), 400
        v = db.session.get(Video, int(vid))
        if not v:
            return jsonify({"error": "video not found"}), 404
        try:
            sf = int(body["startFrame"])
            hf = int(body["holeFrame"])
            ef = int(body["endFrame"])
        except (KeyError, TypeError, ValueError):
            return jsonify({"error": "startFrame, holeFrame, endFrame required"}), 400
        labels = body.get("labels") or {}
        if not isinstance(labels, dict):
            return jsonify({"error": "labels must be object"}), 400
        clean = {k: bool(labels.get(k)) for k in LABEL_KEYS}
        ann = Annotation(
            video_id=v.id,
            start_frame=sf,
            hole_frame=hf,
            end_frame=ef,
            labels_json=json.dumps(clean),
        )
        db.session.add(ann)
        db.session.commit()
        return jsonify(ann.to_api()), 201

    @app.post("/api/infer")
    def infer():
        f = request.files.get("file")
        if not f or not f.filename:
            return jsonify({"error": "file required"}), 400
        suf = Path(f.filename).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suf, delete=False) as tmp:
            p = Path(tmp.name)
            f.save(str(p))
        try:
            frames, fps, w, h, _ = extract_pose_sequence(p)
            x = sequence_to_stgcn_array(frames)
            x_in = resample_time(x, 64)
            device = _model_device
            model = _get_model()
            a = load_adj_for_inference(device)
            xt = model_input_from_numpy(x_in, device)
            with torch.no_grad():
                logits, ui = model(xt, a)
                probs = torch.sigmoid(logits).squeeze(0).cpu().numpy().tolist()
                ui_raw = torch.sigmoid(ui).squeeze(0).cpu().numpy().tolist()

            label_names = LABEL_KEYS
            ruling = {label_names[i]: float(probs[i]) for i in range(len(label_names))}
            meters = {
                "depth": float(ui_raw[0]),
                "lockout": float(ui_raw[1]),
                "barPath": float(ui_raw[2]),
            }

            slim_frames = []
            for fr in frames:
                ilm = fr.get("imageLandmarks")
                pts = None
                if ilm is not None:
                    arr = np.asarray(ilm, dtype=np.float32)
                    pts = []
                    for gi in MEDIAPIPE_INDICES:
                        q = arr[gi]
                        pts.append({"x": float(q[0]), "y": float(q[1]), "v": float(q[2])})
                slim_frames.append(
                    {
                        "frameIndex": fr["frameIndex"],
                        "timeSec": fr["timeSec"],
                        "nodes": pts,
                    }
                )

            return jsonify(
                {
                    "fps": fps,
                    "width": w,
                    "height": h,
                    "frames": slim_frames,
                    "graph": {"numNodes": NUM_NODES, "edges": [[int(a), int(b)] for a, b in EDGES]},
                    "probabilities": ruling,
                    "meters": meters,
                    "note": None
                    if Config.CHECKPOINT_PATH.is_file()
                    else "No checkpoint at checkpoints/stgcn.pt; probabilities are from an untrained model.",
                }
            )
        finally:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
