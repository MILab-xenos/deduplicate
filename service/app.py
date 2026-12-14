#!/usr/bin/env python3
"""
Flask Weld Retrieval & Deduplication Service.
Endpoints:
  - POST /weld/retrieval/create_db
  - POST /weld/retrieval/delete_db
  - POST /weld/retrieval/insert_image
  - POST /weld/retrieval/delete_image
  - POST /weld/retrieval/query_result (also supports GET)
"""

import argparse
import base64
import logging
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import yaml
from flask import Flask, jsonify, request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from service import db as db_ops
from service.engine import WeldRetrievalEngine

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger("weld_service")


def _get_param(key: str, default=None):
    """Read parameter flexibly from JSON body, form data, or URL query string."""
    if request.is_json:
        data = request.get_json(silent=True) or {}
        if key in data:
            return data[key]
    if key in request.form:
        return request.form[key]
    if key in request.args:
        return request.args[key]
    return default


def create_app(config_path: Path) -> Flask:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    svc_cfg = cfg["service"]
    db_root = PROJECT_ROOT / svc_cfg["db_root"]
    db_root.mkdir(parents=True, exist_ok=True)
    poll_interval = float(svc_cfg.get("poll_interval_sec", 2.0))
    batch_limit = int(svc_cfg.get("batch_limit", 100))

    logger.info("Loading seg + dedup models from config.yaml ...")
    engine = WeldRetrievalEngine(cfg, PROJECT_ROOT)
    logger.info("Models loaded on %s", engine.device)

    lock = threading.Lock()
    stop_event = threading.Event()

    def _scheduler_loop():
        logger.info("Background scheduler started (poll=%.1fs, batch_limit=%d)", poll_interval, batch_limit)
        while not stop_event.is_set():
            try:
                pending = db_ops.list_pending_across_dbs(db_root, limit=batch_limit)
                if pending:
                    logger.info("Scheduler picked %d pending image(s)", len(pending))
                    by_db = defaultdict(list)
                    for db_name, img_name, _ in pending:
                        by_db[db_name].append(img_name)

                    for db_name, img_names in by_db.items():
                        p = db_ops.db_paths(db_root, db_name)
                        if not p["sqlite"].exists():
                            continue
                        processed = []
                        for img_name in img_names:
                            img_path = p["images"] / img_name
                            if not img_path.exists():
                                continue
                            stem = Path(img_name).stem
                            # Run heavy GPU segmentation & feature extraction OUTSIDE db lock
                            engine.preprocess_image(
                                img_path,
                                p["segmentation"] / f"{stem}.png",
                                p["features"] / f"{stem}.npz",
                            )
                            if img_path.exists():
                                processed.append(img_name)

                        if processed and p["sqlite"].exists():
                            ret_rows = engine.batch_dedup_db(p["base"])
                            with lock:
                                if p["sqlite"].exists():
                                    db_ops.save_db_retrievals(db_root, db_name, processed, ret_rows)
                            logger.info(
                                "DB '%s': processed %d image(s), detected %d duplicate pair(s)",
                                db_name, len(processed), len(ret_rows),
                            )
            except Exception as e:
                logger.exception("Scheduler error: %s", e)
            stop_event.wait(poll_interval)

    worker = threading.Thread(target=_scheduler_loop, daemon=True)
    worker.start()

    app = Flask(__name__)

    @app.route("/weld/retrieval/create_db", methods=["POST"])
    def api_create_db():
        try:
            db_name = _get_param("db_name")
            with lock:
                db_ops.create_db(db_root, db_name)
            return jsonify({"code": 1, "msg": f"db '{db_name}' created"})
        except Exception as e:
            return jsonify({"code": -999, "msg": str(e)})

    @app.route("/weld/retrieval/delete_db", methods=["POST"])
    def api_delete_db():
        try:
            db_name = _get_param("db_name")
            with lock:
                db_ops.delete_db(db_root, db_name)
            return jsonify({"code": 1})
        except Exception as e:
            return jsonify({"code": -999, "msg": str(e)})

    @app.route("/weld/retrieval/insert_image", methods=["POST"])
    def api_insert_image():
        try:
            db_name = _get_param("db_name")
            image_name = _get_param("image_name")
            p = db_ops.db_paths(db_root, db_ops.validate_name(db_name, "db_name"))
            if not p["sqlite"].exists():
                return jsonify({"code": 0, "msg": f"db '{db_name}' does not exist"})

            if "file_data" in request.files:
                file_bytes = request.files["file_data"].read()
            else:
                raw = _get_param("file_data")
                if raw is None:
                    return jsonify({"code": -999, "msg": "missing file_data"})
                file_bytes = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)

            with lock:
                db_ops.insert_image(db_root, db_name, image_name, file_bytes)
            return jsonify({"code": 1})
        except Exception as e:
            return jsonify({"code": -999, "msg": str(e)})

    @app.route("/weld/retrieval/delete_image", methods=["POST"])
    def api_delete_image():
        try:
            db_name = _get_param("db_name")
            image_name = _get_param("image_name")
            with lock:
                db_ops.delete_image(db_root, db_name, image_name)
            return jsonify({"code": 1})
        except Exception as e:
            return jsonify({"code": -999, "msg": str(e)})

    @app.route("/weld/retrieval/query_result", methods=["POST", "GET"])
    def api_query_result():
        try:
            db_name = _get_param("db_name")
            upload_time = _get_param("upload_time", None)
            if upload_time in ("", None):
                upload_time = None
            else:
                upload_time = float(upload_time)
            with lock:
                value = db_ops.query_db_result(db_root, db_name, upload_time=upload_time)
            return jsonify({"code": 1, "value": value})
        except Exception as e:
            return jsonify({"code": -999, "msg": str(e)})

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "config.yaml"))
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    host = args.host or cfg["service"]["host"]
    port = args.port or int(cfg["service"]["port"])

    app = create_app(Path(args.config))
    app.run(host=host, port=port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
