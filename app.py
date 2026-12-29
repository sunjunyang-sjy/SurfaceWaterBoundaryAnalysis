import base64
import io
import json
import math
import os
import struct
import tempfile
import uuid
import zlib

os.environ.pop("PROJ_LIB", None)

import numpy as np
import rasterio
from flask import Flask, abort, jsonify, make_response, render_template, request, send_file
from rasterio import Affine
from rasterio.enums import Resampling
from rasterio.features import shapes
from rasterio.warp import reproject

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024

RESULTS = {}

MAX_DIM = 3000
PREVIEW_MAX = 900
BOUNDARY_MAX = 1400
MIN_AREA_M2 = 5000.0
MAX_FEATURES = 4000
HIST_BINS = 80

LAND = (232, 237, 242)
WATER = (33, 103, 172)
EDGE = (223, 74, 60)
EXPAND = (44, 160, 96)
SHRINK = (226, 141, 48)
NODATA = (170, 180, 191)


def read_band(ds, index):
    if not 1 <= index <= ds.count:
        raise ValueError("波段号 %d 超出范围，该影像共 %d 个波段" % (index, ds.count))
    h, w = ds.height, ds.width
    step = max(1, int(math.ceil(max(h, w) / MAX_DIM)))
    ow, oh = max(1, w // step), max(1, h // step)
    arr = ds.read(index, out_shape=(oh, ow), masked=True, resampling=Resampling.nearest)
    return np.ma.asarray(arr, dtype="float32").filled(np.nan)


def scene_grid(ds):
    h, w = ds.height, ds.width
    step = max(1, int(math.ceil(max(h, w) / MAX_DIM)))
    ow, oh = max(1, w // step), max(1, h // step)
    return {
        "rows": h,
        "cols": w,
        "rows_out": oh,
        "cols_out": ow,
        "transform": ds.transform * Affine.scale(w / ow, h / oh),
        "crs": ds.crs,
    }


def probe_grid(path):
    with rasterio.open(path) as ds:
        return scene_grid(ds)


def to_grid(arr, meta, target):
    shape = (target["rows_out"], target["cols_out"])
    if meta["crs"] is None or target["crs"] is None:
        return arr if arr.shape == shape else resample_to(arr, shape)
    if (
        arr.shape == shape
        and meta["crs"] == target["crs"]
        and meta["transform"] == target["transform"]
    ):
        return arr
    dst = np.full(shape, np.nan, dtype="float32")
    reproject(
        source=np.ascontiguousarray(arr, dtype="float32"),
        destination=dst,
        src_transform=meta["transform"],
        src_crs=meta["crs"],
        dst_transform=target["transform"],
        dst_crs=target["crs"],
        src_nodata=np.nan,
        dst_nodata=np.nan,
        resampling=Resampling.nearest,
    )
    return dst


def load_scene(path, green_band=0, nir_band=0, nir_path=None, target=None):
    if nir_path:
        gi, ni = green_band or 1, nir_band or 1
        with rasterio.open(path) as ds:
            green = read_band(ds, gi)
            gmeta = scene_grid(ds)
        with rasterio.open(nir_path) as ds:
            nir = read_band(ds, ni)
            nmeta = scene_grid(ds)
    else:
        with rasterio.open(path) as ds:
            count = ds.count
            if green_band or nir_band:
                gi, ni = green_band or 1, nir_band or 1
                if not (1 <= gi <= count and 1 <= ni <= count):
                    raise ValueError("波段号超出范围，该影像共 %d 个波段" % count)
                if gi == ni:
                    raise ValueError("绿光波段与近红外波段不能为同一波段")
            elif count == 1:
                raise ValueError(
                    "该文件仅有 1 个波段（如 QA_PIXEL 质量波段），无法计算 NDWI。"
                    "请在数据源中改用「单波段分幅」模式分别载入绿光与近红外波段"
                    "（Sentinel-2: B3/B4，Landsat 8/9: SR_B3/SR_B5）"
                )
            elif count == 2:
                gi, ni = 1, 2
            elif count == 3:
                gi, ni = 2, 3
            else:
                gi, ni = 3, 4
            green = read_band(ds, gi)
            nir = read_band(ds, ni)
            gmeta = nmeta = scene_grid(ds)

    base = target or gmeta
    green = to_grid(green, gmeta, base)
    nir = to_grid(nir, nmeta, base)

    valid = np.isfinite(green) & np.isfinite(nir)
    valid &= ~((green == 0) & (nir == 0))
    return {
        "green": green,
        "nir": nir,
        "valid": valid,
        "transform": base["transform"],
        "crs": base["crs"],
        "rows": base["rows"],
        "cols": base["cols"],
        "bands": ("B%d / B%d · 分幅" % (gi, ni)) if nir_path else ("B%d / B%d" % (gi, ni)),
        "pixel_area": scene_pixel_area(base["transform"], base["crs"], base["rows_out"]),
    }


def scene_pixel_area(transform, crs, rows):
    if crs is not None and crs.is_geographic:
        lat = transform.f + transform.e * rows / 2.0
        mx = 111320.0 * math.cos(math.radians(lat)) * abs(transform.a)
        my = 111320.0 * abs(transform.e)
        return abs(mx * my)
    return abs(transform.a * transform.e - transform.b * transform.d)


def area_factor(transform, crs, rows):
    if crs is not None and crs.is_geographic:
        lat = transform.f + transform.e * rows / 2.0
        return 111320.0 ** 2 * math.cos(math.radians(lat))
    return 1.0


def parse_roi(raw):
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("框选范围参数格式错误")
    try:
        x0, y0, x1, y1 = [float(p) for p in parts]
    except ValueError:
        raise ValueError("框选范围参数格式错误")
    x0, x1 = sorted((max(0.0, min(x0, 1.0)), max(0.0, min(x1, 1.0))))
    y0, y1 = sorted((max(0.0, min(y0, 1.0)), max(0.0, min(y1, 1.0))))
    if x1 - x0 < 0.01 or y1 - y0 < 0.01:
        raise ValueError("框选范围过小，请重新框选")
    return x0, y0, x1, y1


def crop_scene(scene, roi):
    x0, y0, x1, y1 = roi
    rows, cols = scene["green"].shape
    c0 = min(int(x0 * cols), cols - 1)
    r0 = min(int(y0 * rows), rows - 1)
    c1 = max(min(int(round(x1 * cols)), cols), c0 + 1)
    r1 = max(min(int(round(y1 * rows)), rows), r0 + 1)
    out = dict(scene)
    for key in ("green", "nir", "valid"):
        out[key] = scene[key][r0:r1, c0:c1]
    out["transform"] = scene["transform"] * Affine.translation(c0, r0)
    out["rows"] = r1 - r0
    out["cols"] = c1 - c0
    return out


def compute_ndwi(green, nir):
    den = green + nir
    out = np.full(green.shape, np.nan, dtype="float32")
    ok = np.isfinite(den) & (den != 0)
    out[ok] = (green[ok] - nir[ok]) / den[ok]
    return out


def resample_to(arr, shape):
    h, w = shape
    yi = (np.arange(h) * arr.shape[0] / h).astype(np.int64)
    xi = (np.arange(w) * arr.shape[1] / w).astype(np.int64)
    return arr[yi.clip(0, arr.shape[0] - 1)][:, xi.clip(0, arr.shape[1] - 1)]


def block_mean(arr, step):
    h, w = arr.shape
    ph, pw = (-h) % step, (-w) % step
    p = np.pad(arr.astype("float32"), ((0, ph), (0, pw)), mode="edge")
    p = p.reshape(p.shape[0] // step, step, p.shape[1] // step, step)
    fin = np.isfinite(p)
    cnt = fin.sum(axis=(1, 3))
    total = np.where(fin, p, 0.0).sum(axis=(1, 3))
    out = np.zeros(total.shape, dtype="float32")
    np.divide(total, cnt, out=out, where=cnt > 0)
    return out


def downsample(mask, max_dim):
    step = max(1, int(math.ceil(max(mask.shape) / float(max_dim))))
    if step == 1:
        return mask, 1
    return block_mean(mask, step) >= 0.5, step


def boundary_mask(mask):
    p = np.pad(mask, 1, mode="edge")
    inner = p[0:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, 0:-2] & p[1:-1, 2:]
    return mask & ~inner


def encode_png(rgb):
    h, w = rgb.shape[:2]
    raw = bytearray()
    for row in rgb:
        raw.append(0)
        raw.extend(row.tobytes())

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )


def render_water(mask, valid=None):
    img = np.empty(mask.shape + (3,), dtype="uint8")
    img[...] = LAND
    if valid is not None:
        img[~valid] = NODATA
    img[mask] = WATER
    img[boundary_mask(mask)] = EDGE
    return encode_png(img)


def render_change(w1, w2, both=None):
    img = np.empty(w1.shape + (3,), dtype="uint8")
    img[...] = LAND
    if both is not None:
        img[~both] = NODATA
    img[w1 & w2] = WATER
    img[~w1 & w2] = EXPAND
    img[w1 & ~w2] = SHRINK
    return encode_png(img)


def ring_area(ring):
    x = np.asarray([p[0] for p in ring], dtype="float64")
    y = np.asarray([p[1] for p in ring], dtype="float64")
    return abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) / 2.0


def boundary_geojson(mask, transform, unit_area):
    feats = []
    for geom, _ in shapes(mask.astype("uint8"), mask=mask, transform=transform, connectivity=4):
        coords = geom["coordinates"]
        outer = coords[0] if geom["type"] == "Polygon" else coords[0][0]
        size = ring_area(outer) * unit_area
        if size >= MIN_AREA_M2:
            feats.append((size, geom))
    feats.sort(key=lambda item: item[0], reverse=True)
    feats = feats[:MAX_FEATURES]
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"area_km2": round(size / 1e6, 4)},
                "geometry": geom,
            }
            for size, geom in feats
        ],
    }


def data_uri(png_bytes):
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def ndwi_hist(nd):
    values = nd[np.isfinite(nd)]
    if values.size == 0:
        return [0] * HIST_BINS
    counts, _ = np.histogram(np.clip(values, -1.0, 1.0), bins=HIST_BINS, range=(-1.0, 1.0))
    return counts.astype(int).tolist()


def run_analysis(path1, path2, threshold, green_band=0, nir_band=0, nir_path1=None, nir_path2=None, roi=None):
    grid = probe_grid(path1)
    s1 = load_scene(path1, green_band, nir_band, nir_path1, grid)
    s2 = load_scene(path2, green_band, nir_band, nir_path2, grid)
    if roi:
        s1 = crop_scene(s1, roi)
        s2 = crop_scene(s2, roi)

    pa = s1["pixel_area"]
    nd1 = compute_ndwi(s1["green"], s1["nir"])
    nd2 = compute_ndwi(s2["green"], s2["nir"])
    w1 = (np.nan_to_num(nd1, nan=-2.0) >= threshold) & s1["valid"]
    w2 = (np.nan_to_num(nd2, nan=-2.0) >= threshold) & s2["valid"]

    both = s1["valid"] & s2["valid"]
    w1c = w1 & both
    w2c = w2 & both
    identical = bool(np.array_equal(np.nan_to_num(nd1, nan=-9.0), np.nan_to_num(nd2, nan=-9.0)))

    area1 = float(w1.sum()) * pa / 1e6
    area2 = float(w2.sum()) * pa / 1e6
    expand = float((w2c & ~w1c).sum()) * pa / 1e6
    shrink = float((w1c & ~w2c).sum()) * pa / 1e6
    stable = float((w1c & w2c).sum()) * pa / 1e6
    overlap = float(both.sum()) * pa / 1e6
    net = area2 - area1
    base = max(int(s1["valid"].sum()), int(s2["valid"].sum()), 1)
    overlap_rate = float(both.sum()) / base * 100

    w1p, step_p = downsample(w1, PREVIEW_MAX)
    w2p, _ = downsample(w2, PREVIEW_MAX)
    if step_p > 1:
        b1p = block_mean(s1["valid"], step_p) >= 0.5
        b2p = block_mean(s2["valid"], step_p) >= 0.5
        bothp = block_mean(both, step_p) >= 0.5
    else:
        b1p, b2p, bothp = s1["valid"], s2["valid"], both

    w1b, step_b = downsample(w1, BOUNDARY_MAX)
    w2b, _ = downsample(w2, BOUNDARY_MAX)

    tb = s1["transform"] * Affine.scale(step_b, step_b)
    unit = area_factor(s1["transform"], s1["crs"], w1.shape[0])
    key = uuid.uuid4().hex

    change_png = render_change(w1p & bothp, w2p & bothp, bothp)
    RESULTS[key] = {
        "water1": json.dumps(boundary_geojson(w1b, tb, unit), ensure_ascii=False),
        "water2": json.dumps(boundary_geojson(w2b, tb, unit), ensure_ascii=False),
        "change_png": change_png,
    }
    for old in list(RESULTS.keys())[:-20]:
        RESULTS.pop(old, None)

    data = {
        "key": key,
        "stats": {
            "threshold": round(threshold, 2),
            "rows": s1["rows"],
            "cols": s1["cols"],
            "resolution": round(math.sqrt(pa), 1),
            "bands": s1["bands"],
            "crs": s1["crs"].to_string() if s1["crs"] else "未知",
            "area1": round(area1, 4),
            "area2": round(area2, 4),
            "stable": round(stable, 4),
            "expand": round(expand, 4),
            "shrink": round(shrink, 4),
            "net": round(net, 4),
            "change": round(expand + shrink, 4),
            "rate": round(net / area1 * 100, 2) if area1 > 0 else 0.0,
            "change_rate": round((expand + shrink) / area1 * 100, 2) if area1 > 0 else 0.0,
            "overlap": round(overlap, 4),
            "overlap_rate": round(overlap_rate, 2),
            "identical": identical,
            "roi": bool(roi),
        },
        "hist": {
            "bins": HIST_BINS,
            "period1": ndwi_hist(nd1),
            "period2": ndwi_hist(nd2),
        },
        "images": {
            "water1": data_uri(render_water(w1p, b1p)),
            "water2": data_uri(render_water(w2p, b2p)),
            "change": data_uri(change_png),
        },
        "downloads": {
            "water1": "/download/%s/water1" % key,
            "water2": "/download/%s/water2" % key,
            "change": "/download/%s/change" % key,
        },
    }
    return data


def save_temp(file):
    fd, path = tempfile.mkstemp(suffix=".tif")
    os.close(fd)
    file.save(path)
    return path


@app.route("/")
def index():
    resp = make_response(render_template("index.html"))
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/analyze", methods=["POST"])
def analyze_api():
    f1 = request.files.get("file1")
    f2 = request.files.get("file2")
    if not f1 or not f1.filename or not f2 or not f2.filename:
        return jsonify({"ok": False, "error": "请上传两期遥感影像"}), 400
    try:
        threshold = float(request.form.get("threshold", 0))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "NDWI 阈值格式不正确"}), 400
    threshold = max(-1.0, min(1.0, threshold))
    try:
        green_band = int(request.form.get("green_band") or 0)
        nir_band = int(request.form.get("nir_band") or 0)
    except ValueError:
        return jsonify({"ok": False, "error": "波段号必须为正整数"}), 400

    try:
        roi = parse_roi(request.form.get("roi"))
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    nf1 = request.files.get("file1_nir")
    nf2 = request.files.get("file2_nir")
    split = bool(nf1 and nf1.filename and nf2 and nf2.filename)

    temps = []
    try:
        p1 = save_temp(f1)
        p2 = save_temp(f2)
        temps += [p1, p2]
        q1 = q2 = None
        if split:
            q1 = save_temp(nf1)
            q2 = save_temp(nf2)
            temps += [q1, q2]
        data = run_analysis(p1, p2, threshold, green_band, nir_band, q1, q2, roi)
    except Exception as exc:
        return jsonify({"ok": False, "error": "分析失败：%s" % exc}), 400
    finally:
        for p in temps:
            if os.path.exists(p):
                os.remove(p)
    return jsonify({"ok": True, "data": data})


@app.route("/download/<key>/<kind>")
def download(key, kind):
    item = RESULTS.get(key)
    if not item:
        abort(404)
    if kind == "change":
        return send_file(
            io.BytesIO(item["change_png"]),
            mimetype="image/png",
            download_name="水域变化图.png",
            as_attachment=True,
        )
    if kind in ("water1", "water2"):
        name = "前期水体边界.geojson" if kind == "water1" else "后期水体边界.geojson"
        resp = send_file(
            io.BytesIO(item[kind].encode("utf-8")),
            mimetype="application/geo+json",
            download_name=name,
            as_attachment=True,
        )
        resp.headers["Content-Type"] = "application/geo+json; charset=utf-8"
        return resp
    abort(404)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
