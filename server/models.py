from __future__ import annotations

import json
from datetime import datetime

from server.extensions import db
from squatcv.labels import LABEL_KEYS

__all__ = ["Video", "Annotation", "LABEL_KEYS"]


class Video(db.Model):
    __tablename__ = "videos"

    id = db.Column(db.Integer, primary_key=True)
    rel_path = db.Column(db.String(512), unique=True, nullable=False)
    display_name = db.Column(db.String(256), nullable=False)
    meet = db.Column(db.String(128), default="")
    weight_class = db.Column(db.String(64), default="")
    fps = db.Column(db.Float, nullable=False)
    duration_sec = db.Column(db.Float, nullable=False)
    frame_count = db.Column(db.Integer, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    annotations = db.relationship("Annotation", backref="video", lazy=True, cascade="all, delete-orphan")


class Annotation(db.Model):
    __tablename__ = "annotations"

    id = db.Column(db.Integer, primary_key=True)
    video_id = db.Column(db.Integer, db.ForeignKey("videos.id"), nullable=False)
    start_frame = db.Column(db.Integer, nullable=False)
    hole_frame = db.Column(db.Integer, nullable=False)
    end_frame = db.Column(db.Integer, nullable=False)
    labels_json = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def labels_dict(self) -> dict[str, bool]:
        return json.loads(self.labels_json)

    def to_api(self) -> dict:
        return {
            "id": self.id,
            "videoId": self.video_id,
            "startFrame": self.start_frame,
            "holeFrame": self.hole_frame,
            "endFrame": self.end_frame,
            "labels": self.labels_dict(),
            "createdAt": self.created_at.isoformat() if self.created_at else None,
        }
