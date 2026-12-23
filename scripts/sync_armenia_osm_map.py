"""Download Geofabrik Armenia OpenStreetMap PBF (~51 MB) and build a compact local SQLite POI index (~2-4 MB).

At runtime, CustomerSearchAgent queries `data/armenia_pois.sqlite` via Python's built-in `sqlite3`
in ~3-5ms with ZERO external network calls, ZERO 504 Overpass rate-limits, and ZERO extra runtime dependencies.

Usage:
    .venv/bin/python -m scripts.sync_armenia_osm_map
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import time
from pathlib import Path

import httpx

GEOFABRIK_ARMENIA_URL = "https://download.geofabrik.de/asia/armenia-latest.osm.pbf"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "armenia_pois.sqlite"

BUSINESS_TAG_KEYS = ("shop", "amenity", "office", "craft", "tourism", "healthcare", "industrial")

# Exclude non-commercial civic/infrastructure amenities so B2B search stays clean
EXCLUDED_AMENITIES = {
    "bench",
    "waste_basket",
    "recycling",
    "toilets",
    "drinking_water",
    "fountain",
    "parking",
    "parking_space",
    "bicycle_parking",
    "shelter",
    "post_box",
    "telephone",
    "atm",
    "vending_machine",
    "place_of_worship",
    "grave_yard",
    "clock",
    "bbq",
    "fire_hydrant",
    "water_point",
    "public_bookcase",
}

CITY_HINTS: list[tuple[str, tuple[float, float, float, float]]] = [
    ("Yerevan", (40.10, 44.40, 40.25, 44.60)),
    ("Gyumri", (40.74, 43.80, 40.84, 43.89)),
    ("Vanadzor", (40.78, 44.44, 40.85, 44.54)),
    ("Dilijan", (40.72, 44.82, 40.77, 44.90)),
    ("Abovyan", (40.25, 44.60, 40.30, 44.66)),
    ("Vagharshapat", (40.14, 44.27, 40.20, 44.32)),
    ("Kapan", (39.18, 46.37, 39.23, 46.44)),
    ("Hrazdan", (40.48, 44.74, 40.55, 44.80)),
]


def _infer_city(lat: float | None, lon: float | None, addr_city: str | None) -> str:
    if addr_city and addr_city.strip():
        c = addr_city.strip()
        low = c.lower()
        if any(k in low for k in ("yerevan", "ереван", "երևան")):
            return "Yerevan"
        if any(k in low for k in ("gyumri", "гюмри", "գյումրի")):
            return "Gyumri"
        if any(k in low for k in ("vanadzor", "ванадзор", "վանաձոր")):
            return "Vanadzor"
        if any(k in low for k in ("dilijan", "дилижан", "դիլիջան")):
            return "Dilijan"
        return c
    if lat is not None and lon is not None:
        for cname, (s, w, n, e) in CITY_HINTS:
            if s <= lat <= n and w <= lon <= e:
                return cname
    return "Armenia"


def build_armenia_poi_index(output_path: Path = DEFAULT_OUTPUT_PATH, pbf_path: Path | None = None) -> int:
    try:
        import osmium  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError("Install osmium first: pip install osmium") from exc

    t0 = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pbf_file: Path | None = None

    if pbf_path is None:
        fd, tmp_name = tempfile.mkstemp(suffix=".osm.pbf", prefix="armenia_")
        os.close(fd)
        tmp_pbf_file = Path(tmp_name)
        print(f"Downloading {GEOFABRIK_ARMENIA_URL} ...")
        with httpx.Client(timeout=180.0, follow_redirects=True) as client:
            with client.stream("GET", GEOFABRIK_ARMENIA_URL) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                done = 0
                with tmp_pbf_file.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)
                        done += len(chunk)
        print(f"Downloaded {done / (1024 * 1024):.1f} MB (expected {total / (1024 * 1024):.1f} MB) in {time.perf_counter() - t0:.1f}s")
        pbf_path = tmp_pbf_file

    rows: list[tuple] = []

    class BusinessPOIHandler(osmium.SimpleHandler):
        def _collect(self, obj, el_type: str, lat: float | None, lon: float | None) -> None:
            tags = obj.tags
            if not tags:
                return
            name = (
                tags.get("name:hy")
                or tags.get("name")
                or tags.get("name:en")
                or tags.get("name:ru")
                or ""
            ).strip()
            if not name:
                return

            cat_key = ""
            cat_val = ""
            for k in BUSINESS_TAG_KEYS:
                v = tags.get(k)
                if v:
                    if k == "amenity" and v in EXCLUDED_AMENITIES:
                        return
                    cat_key = k
                    cat_val = str(v).strip().lower()
                    break
            if not cat_key:
                return

            name_all = " | ".join(
                dict.fromkeys(
                    v.strip()
                    for v in (
                        tags.get("name:hy"),
                        tags.get("name"),
                        tags.get("name:en"),
                        tags.get("name:ru"),
                        tags.get("brand"),
                        tags.get("description"),
                    )
                    if v and v.strip()
                )
            )
            phone = tags.get("phone") or tags.get("contact:phone") or tags.get("mobile")
            email = tags.get("email") or tags.get("contact:email")
            website = (
                tags.get("website")
                or tags.get("contact:website")
                or tags.get("contact:facebook")
                or tags.get("contact:instagram")
            )
            street = tags.get("addr:street") or tags.get("addr:street:hy") or ""
            housenumber = tags.get("addr:housenumber") or ""
            address = f"{street} {housenumber}".strip() or None
            city = _infer_city(lat, lon, tags.get("addr:city") or tags.get("addr:city:en"))
            richness = (3 if phone else 0) + (3 if website else 0) + (2 if email else 0) + (1 if address else 0)

            rows.append(
                (
                    el_type,
                    int(obj.id),
                    name[:140],
                    name_all[:300],
                    cat_key,
                    cat_val,
                    city[:80],
                    address[:160] if address else None,
                    phone[:80] if phone else None,
                    email[:120] if email else None,
                    website[:240] if website else None,
                    lat,
                    lon,
                    richness,
                )
            )

        def node(self, n) -> None:
            lat = n.location.lat if n.location.valid() else None
            lon = n.location.lon if n.location.valid() else None
            self._collect(n, "node", lat, lon)

        def way(self, w) -> None:
            # Ways (buildings with shop/office/clinic tags!) often have even better contacts than nodes
            self._collect(w, "way", None, None)

    try:
        handler = BusinessPOIHandler()
        handler.apply_file(str(pbf_path), locations=False)

        tmp_db = output_path.with_suffix(".sqlite.tmp")
        if tmp_db.exists():
            tmp_db.unlink()

        conn = sqlite3.connect(str(tmp_db))
        conn.execute(
            """
            CREATE TABLE pois (
                osm_type TEXT NOT NULL,
                osm_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                name_search TEXT NOT NULL,
                tag_key TEXT NOT NULL,
                tag_val TEXT NOT NULL,
                city TEXT NOT NULL,
                address TEXT,
                phone TEXT,
                email TEXT,
                website TEXT,
                lat REAL,
                lon REAL,
                richness INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.executemany(
            "INSERT INTO pois VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.execute("CREATE INDEX ix_pois_tag ON pois(tag_key, tag_val, richness DESC)")
        conn.execute("CREATE INDEX ix_pois_city ON pois(city, tag_key, tag_val)")
        conn.execute("CREATE INDEX ix_pois_richness ON pois(richness DESC)")
        conn.commit()
        conn.execute("VACUUM")
        conn.close()

        tmp_db.replace(output_path)
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(
            f"Built local Armenia POI index: {len(rows):,} real businesses saved to {output_path} "
            f"({size_mb:.2f} MB) in {time.perf_counter() - t0:.1f}s"
        )
        return len(rows)
    finally:
        if tmp_pbf_file and tmp_pbf_file.exists():
            tmp_pbf_file.unlink()


if __name__ == "__main__":
    build_armenia_poi_index()
