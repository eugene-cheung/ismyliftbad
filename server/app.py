from __future__ import annotations

from pathlib import Path

from flask import Flask, abort, send_from_directory
from flask_cors import CORS

from server.config import Config
from server.extensions import db
from server.routes import register_routes


def create_app() -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config.from_object(Config)
    db.init_app(app)
    CORS(app, resources={r"/api/*": {"origins": "*"}})
    register_routes(app)

    @app.route("/uploads/<path:sub>")
    def serve_uploads(sub: str):
        return send_from_directory(Config.DATA_DIR / "uploads", sub, as_attachment=False)

    web_dist: Path = Config.BASE_DIR / "web" / "dist"
    if web_dist.is_dir():

        @app.get("/", defaults={"path": ""})
        @app.get("/<path:path>")
        def spa(path: str):
            if path.startswith("api"):
                abort(404)
            if path:
                candidate = web_dist / path
                if candidate.is_file():
                    return send_from_directory(web_dist, path)
            return send_from_directory(web_dist, "index.html")

    with app.app_context():
        db.create_all()

    return app
