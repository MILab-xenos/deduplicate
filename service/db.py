"""SQLite and filesystem management for weld retrieval libraries."""

import json
import re
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_\-\.\u4e00-\u9fa5]+$")


def validate_name(name: str, field: str = "name") -> str:
    name = (name or "").strip()
    if not name or "/" in name or "\\" in name or ".." in name or not _SAFE_NAME_RE.match(name):
        raise ValueError(f"Invalid {field}: {name!r}")
    return name


def db_paths(db_root: Path, db_name: str) -> Dict[str, Path]:
    base = db_root / db_name
    return {
        "base": base,
        "images": base / "images",
        "segmentation": base / "segmentation",
        "features": base / "features",
        "sqlite": base / "retrieval.db",
    }


def _connect(sqlite_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(sqlite_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    return conn


def create_db(db_root: Path, db_name: str) -> Path:
    db_name = validate_name(db_name, "db_name")
    p = db_paths(db_root, db_name)
    for key in ("base", "images", "segmentation", "features"):
        p[key].mkdir(parents=True, exist_ok=True)

    with _connect(p["sqlite"]) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS images (
                image_name TEXT PRIMARY KEY,
                upload_time REAL NOT NULL,
                retrieval_status INTEGER NOT NULL DEFAULT 0,
                retrieval_time REAL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS retrievals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_name TEXT NOT NULL,
                target_name TEXT NOT NULL,
                paired_coordinates TEXT NOT NULL
            )
            """
        )
        conn.commit()
    return p["base"]


def delete_db(db_root: Path, db_name: str) -> None:
    db_name = validate_name(db_name, "db_name")
    base = db_root / db_name
    if not base.exists():
        raise FileNotFoundError(f"DB does not exist: {db_name}")
    shutil.rmtree(base)


def insert_image(db_root: Path, db_name: str, image_name: str, file_bytes: bytes) -> float:
    db_name = validate_name(db_name, "db_name")
    image_name = validate_name(image_name, "image_name")
    p = db_paths(db_root, db_name)
    if not p["sqlite"].exists():
        raise FileNotFoundError(f"DB does not exist: {db_name}")

    img_path = p["images"] / image_name
    img_path.write_bytes(file_bytes)
    now = time.time()

    with _connect(p["sqlite"]) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO images (image_name, upload_time, retrieval_status, retrieval_time)
            VALUES (?, ?, 0, NULL)
            """,
            (image_name, now),
        )
        conn.commit()
    return now


def delete_image(db_root: Path, db_name: str, image_name: str) -> None:
    db_name = validate_name(db_name, "db_name")
    image_name = validate_name(image_name, "image_name")
    p = db_paths(db_root, db_name)
    if not p["sqlite"].exists():
        raise FileNotFoundError(f"DB does not exist: {db_name}")

    stem = Path(image_name).stem
    (p["images"] / image_name).unlink(missing_ok=True)
    (p["segmentation"] / f"{stem}.png").unlink(missing_ok=True)
    (p["features"] / f"{stem}.npz").unlink(missing_ok=True)

    with _connect(p["sqlite"]) as conn:
        conn.execute("DELETE FROM images WHERE image_name = ?", (image_name,))
        conn.execute(
            "DELETE FROM retrievals WHERE source_name = ? OR target_name = ?",
            (image_name, image_name),
        )
        conn.commit()


def list_pending_across_dbs(db_root: Path, limit: int = 100) -> List[Tuple[str, str, float]]:
    """Scan all DBs in db_root for unprocessed images, ordered globally by upload_time ASC."""
    if not db_root.exists():
        return []

    pending: List[Tuple[str, str, float]] = []
    for sub in sorted(db_root.iterdir()):
        if not sub.is_dir():
            continue
        p = db_paths(db_root, sub.name)
        if not p["sqlite"].exists():
            continue

        # Fast check: compare file count in images/ vs segmentation/ AND SQLite status=0
        n_imgs = sum(1 for f in p["images"].iterdir() if f.is_file()) if p["images"].exists() else 0
        n_segs = sum(1 for f in p["segmentation"].iterdir() if f.is_file()) if p["segmentation"].exists() else 0
        with _connect(p["sqlite"]) as conn:
            rows = conn.execute(
                "SELECT image_name, upload_time FROM images WHERE retrieval_status = 0 ORDER BY upload_time ASC"
            ).fetchall()
            if n_imgs != n_segs and not rows:
                # Fallback if files exist without segmentation
                seg_stems = {f.stem for f in p["segmentation"].iterdir() if f.is_file()}
                all_rows = conn.execute(
                    "SELECT image_name, upload_time FROM images ORDER BY upload_time ASC"
                ).fetchall()
                rows = [r for r in all_rows if Path(r["image_name"]).stem not in seg_stems]

        for r in rows:
            pending.append((sub.name, r["image_name"], float(r["upload_time"])))

    pending.sort(key=lambda x: x[2])
    return pending[:limit]


def save_db_retrievals(
    db_root: Path,
    db_name: str,
    processed_names: List[str],
    retrieval_rows: List[Dict],
) -> None:
    """Replace retrievals table for this DB and mark processed images as retrieval_status=1."""
    p = db_paths(db_root, db_name)
    if not p["sqlite"].exists():
        return
    now = time.time()
    with _connect(p["sqlite"]) as conn:
        conn.execute("DELETE FROM retrievals")
        for r in retrieval_rows:
            conn.execute(
                "INSERT INTO retrievals (source_name, target_name, paired_coordinates) VALUES (?, ?, ?)",
                (r["source_name"], r["target_name"], json.dumps(r["paired_coordinates"], ensure_ascii=False)),
            )
        for img_name in processed_names:
            conn.execute(
                "UPDATE images SET retrieval_status = 1, retrieval_time = ? WHERE image_name = ?",
                (now, img_name),
            )
        conn.commit()


def query_db_result(db_root: Path, db_name: str, upload_time: Optional[float] = None) -> Dict:
    db_name = validate_name(db_name, "db_name")
    p = db_paths(db_root, db_name)
    if not p["sqlite"].exists():
        raise FileNotFoundError(f"DB does not exist: {db_name}")

    with _connect(p["sqlite"]) as conn:
        if upload_time is None:
            img_rows = conn.execute("SELECT * FROM images ORDER BY upload_time ASC").fetchall()
            ret_rows = conn.execute("SELECT * FROM retrievals ORDER BY id ASC").fetchall()
        else:
            img_rows = conn.execute(
                "SELECT * FROM images WHERE upload_time > ? ORDER BY upload_time ASC",
                (float(upload_time),),
            ).fetchall()
            names = {r["image_name"] for r in img_rows}
            all_ret = conn.execute("SELECT * FROM retrievals ORDER BY id ASC").fetchall()
            ret_rows = [
                r for r in all_ret if r["source_name"] in names or r["target_name"] in names
            ]

    images_out = [
        {
            "image_name": r["image_name"],
            "upload_time": r["upload_time"],
            "retrieval_status": bool(r["retrieval_status"]),
            "retrieval_time": r["retrieval_time"],
        }
        for r in img_rows
    ]
    retrievals_out = [
        {
            "source_name": r["source_name"],
            "target_name": r["target_name"],
            "paired_coordinates": json.loads(r["paired_coordinates"]),
        }
        for r in ret_rows
    ]
    return {"images": images_out, "retrievals": retrievals_out}
