"""PDF vector-path adapter (compatibility entry, EXPERIMENTAL).

Digitised curves are not instrument data: their extremes need not coincide with
the original sample points, the vertical axis may be in arbitrary units, and
the extracted scatter is rendering precision rather than instrument noise.
Everything produced here is tagged ``PDF_DIGITIZED`` downstream.

Two back-ends are supported; the first available one is used:
  * PyMuPDF (``fitz``), ``page.get_drawings()``  -- preferred, as in the spec
  * pdfplumber ``page.curves``                   -- pure-python fallback

Axis calibration uses the text of the tick labels.  When the labels cannot be
parsed, an explicit two-point calibration must be given in the manifest;
otherwise extraction fails rather than inventing a potential scale.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..models import CVTrace, SampleMeta
from .raw_cv import POTENTIAL_SCALE, UNIT_SCALE, InputError

_NUM = re.compile(r"^[-+−–]?\d+(?:\.\d+)?$")


class PdfSupportError(RuntimeError):
    """No PDF back-end installed, or the page content could not be interpreted."""


def _backend():
    try:
        import fitz  # type: ignore
        return "fitz", fitz
    except Exception:  # noqa: BLE001
        pass
    try:
        import pdfplumber  # type: ignore
        return "pdfplumber", pdfplumber
    except Exception as exc:  # noqa: BLE001
        raise PdfSupportError("PDF input needs PyMuPDF or pdfplumber; neither is importable") from exc


def _num(text: str) -> float | None:
    t = text.strip().replace("−", "-").replace("–", "-").replace("—", "-")
    if not _NUM.match(t):
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _open_page(path: Path, page_no: int):
    kind, mod = _backend()
    if kind == "fitz":
        doc = mod.open(str(path))
        if page_no < 1 or page_no > doc.page_count:
            raise PdfSupportError(f"page {page_no} outside 1..{doc.page_count}")
        page = doc[page_no - 1]
        return kind, doc, page
    pdf = mod.open(str(path))
    if page_no < 1 or page_no > len(pdf.pages):
        raise PdfSupportError(f"page {page_no} outside 1..{len(pdf.pages)}")
    return kind, pdf, pdf.pages[page_no - 1]


def _close(obj):
    for meth in ("close",):
        f = getattr(obj, meth, None)
        if callable(f):
            try:
                f()
            except Exception:  # noqa: BLE001
                pass


def _page_paths(kind: str, page, min_points: int) -> list[dict]:
    out = []
    if kind == "fitz":
        for i, d in enumerate(page.get_drawings()):
            pts = []
            for item in d.get("items", []):
                if item[0] == "l":
                    if not pts:
                        pts.append((float(item[1].x), float(item[1].y)))
                    pts.append((float(item[2].x), float(item[2].y)))
                elif item[0] == "c":
                    if not pts:
                        pts.append((float(item[1].x), float(item[1].y)))
                    pts.append((float(item[4].x), float(item[4].y)))
                elif item[0] == "re":
                    r = item[1]
                    pts.extend([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)])
            if len(pts) >= 2:
                arr = np.asarray(pts, float)
                out.append({"index": i, "points": arr, "color": d.get("color"),
                            "width": d.get("width"), "dashes": d.get("dashes"),
                            "bbox": (float(arr[:, 0].min()), float(arr[:, 1].min()),
                                     float(arr[:, 0].max()), float(arr[:, 1].max())),
                            "n_points": len(pts)})
    else:
        paths = list(getattr(page, "curves", []) or []) + list(getattr(page, "lines", []) or [])
        for i, c in enumerate(paths):
            pts = c.get("pts") or []
            if len(pts) < 2:
                continue
            arr = np.asarray([(float(p[0]), float(p[1])) for p in pts], float)
            out.append({"index": i, "points": arr,
                        "color": c.get("stroking_color") or c.get("non_stroking_color"),
                        "width": c.get("linewidth"), "dashes": c.get("dash"),
                        "bbox": (float(arr[:, 0].min()), float(arr[:, 1].min()),
                                 float(arr[:, 0].max()), float(arr[:, 1].max())),
                        "n_points": len(pts)})
    return [p for p in out if p["n_points"] >= min_points]


def _words(kind: str, page) -> list[dict]:
    return _merge_signs(_raw_words(kind, page))


def _raw_words(kind: str, page) -> list[dict]:
    if kind == "fitz":
        res = []
        for w in page.get_text("words"):
            res.append({"text": w[4], "x0": w[0], "x1": w[2], "top": w[1], "bottom": w[3]})
        return res
    res = []
    for w in page.extract_words(use_text_flow=False):
        res.append({"text": w["text"], "x0": w["x0"], "x1": w["x1"],
                    "top": w["top"], "bottom": w["bottom"]})
    return res


_SIGNS = {"-", "−", "–", "—", "‐"}


def _merge_signs(words: list[dict]) -> list[dict]:
    """Matplotlib writes a unicode minus as a separate glyph; glue it to its number."""
    out, used = [], set()
    for i, w in enumerate(words):
        if i in used:
            continue
        if w["text"].strip() in _SIGNS:
            best, best_dx = None, 1e9
            for j, c in enumerate(words):
                if j == i or j in used or _num(c["text"]) is None:
                    continue
                overlap = min(w["bottom"], c["bottom"]) - max(w["top"], c["top"])
                dx = c["x0"] - w["x1"]
                if overlap > 0 and -1.0 <= dx <= 6.0 and dx < best_dx:
                    best, best_dx = j, dx
            if best is not None:
                c = words[best]
                out.append({"text": "-" + c["text"], "x0": w["x0"], "x1": c["x1"],
                            "top": min(w["top"], c["top"]), "bottom": max(w["bottom"], c["bottom"])})
                used.add(best)
                used.add(i)
                continue
        out.append(w)
    return out


def _ticks_along(words, bbox, axis: str, max_dist: float = 45.0):
    """Return sorted [(coord, value)] for tick labels next to the plot box."""
    x0, y0, x1, y1 = bbox
    picks = []
    for w in words:
        v = _num(w["text"])
        if v is None:
            continue
        cx = 0.5 * (w["x0"] + w["x1"])
        cy = 0.5 * (w["top"] + w["bottom"])
        if axis == "x":
            # labels sit just below the plot box and inside its horizontal span
            if y1 + 1 <= cy <= y1 + max_dist and x0 - 15 <= cx <= x1 + 15:
                picks.append((cy, cx, v))
        else:
            # labels sit just left of the plot box and inside its vertical span
            if x0 - max_dist <= cx <= x0 - 1 and y0 - 5 <= cy <= y1 + 5:
                picks.append((cx, cy, v))
    if len(picks) < 2:
        return []
    # cluster on the perpendicular coordinate (row for x, column for y)
    picks.sort(key=lambda p: p[0])
    rows = [[picks[0]]]
    for p in picks[1:]:
        if abs(p[0] - rows[-1][-1][0]) <= 8.0:
            rows[-1].append(p)
        else:
            rows.append([p])
    rows.sort(key=len, reverse=True)
    row = rows[0]
    row.sort(key=lambda p: p[1])
    return [(p[1], p[2]) for p in row]


def _fit(ticks):
    """Robust linear value = m*coord + b; non-tick text is rejected iteratively."""
    if len(ticks) < 2:
        return None
    xs = np.array([t[0] for t in ticks], float)
    vs = np.array([t[1] for t in ticks], float)
    keep = np.ones(xs.size, bool)
    for _ in range(3):
        if keep.sum() < 2 or np.unique(vs[keep]).size < 2 or np.ptp(xs[keep]) <= 0:
            return None
        m, b = np.polyfit(xs[keep], vs[keep], 1)
        resid = np.abs(vs - (m * xs + b))
        thresh = max(1e-6, 0.25 * float(np.median(np.abs(np.diff(np.sort(vs[keep]))))))
        new_keep = resid <= thresh
        if new_keep.sum() < 2 or np.array_equal(new_keep, keep):
            keep = new_keep if new_keep.sum() >= 2 else keep
            break
        keep = new_keep
    if keep.sum() < 2 or keep.sum() < 3 or keep.sum() < 0.6 * len(ticks):
        # too few consistent labels to trust the axis scale
        return None
    # a linear axis calibration must be strictly monotonic in the coordinate; a
    # non-monotonic tick set means labels were lost (e.g. the minus glyph is a
    # path, not text) and any fit would be wrong
    order = np.argsort(xs[keep])
    vals = vs[keep][order]
    d = np.diff(vals)
    if not (np.all(d > 1e-9) or np.all(d < -1e-9)):
        return None
    m, b = np.polyfit(xs[keep], vs[keep], 1)
    resid = float(np.max(np.abs(vs[keep] - (m * xs[keep] + b))))
    return {"m": float(m), "b": float(b), "max_residual": resid, "n_ticks": int(keep.sum()),
            "rejected_ticks": int((~keep).sum())}


def inspect_pdf(path: str | Path, page_numbers: list[int] | None = None, min_points: int = 50) -> dict:
    """Describe candidate curves and the axis calibration found on each page."""
    p = Path(path)
    if not p.exists():
        raise InputError(f"PDF not found: {p}")
    kind, doc, _ = _open_page(p, 1)
    try:
        n_pages = doc.page_count if kind == "fitz" else len(doc.pages)
    finally:
        pass
    report = {"backend": kind, "file": str(p), "pages": []}
    for pno in (page_numbers or range(1, n_pages + 1)):
        if pno > n_pages:
            continue
        kind, doc2, page = _open_page(p, pno)
        curves = _page_paths(kind, page, min_points)
        words = _words(kind, page)
        entries = []
        for c in curves:
            bbox = c["bbox"]
            xt = _ticks_along(words, bbox, "x")
            yt = _ticks_along(words, bbox, "y")
            entries.append({
                "curve_index": c["index"], "n_points": c["n_points"], "color": c["color"],
                "bbox": [round(v, 2) for v in bbox],
                "x_ticks_found": len(xt), "y_ticks_found": len(yt),
                "x_calibration": _fit(xt), "y_calibration": _fit(yt),
            })
        report["pages"].append({"page": pno, "n_paths": len(curves), "curves": entries})
        _close(doc2)
    return report


def load_pdf_cv(spec: dict, base_dir: str | Path) -> CVTrace:
    base = Path(base_dir)
    p = Path(spec["file"]) if Path(spec["file"]).is_absolute() else base / spec["file"]
    if not p.exists():
        raise InputError(f"PDF not found: {p}")
    page_no = int(spec.get("page", 1))
    min_points = int(spec.get("min_points", 50))
    kind, doc, page = _open_page(p, page_no)
    try:
        curves = _page_paths(kind, page, min_points)
        if not curves:
            raise PdfSupportError(f"{p.name} page {page_no}: no path with >= {min_points} points")
        bbox_filter = spec.get("bbox")
        if bbox_filter:
            bx0, by0, bx1, by1 = [float(v) for v in bbox_filter]
            curves = [c for c in curves
                      if bx0 <= c["bbox"][0] and c["bbox"][2] <= bx1
                      and by0 <= c["bbox"][1] and c["bbox"][3] <= by1]
            if not curves:
                raise PdfSupportError("no curve lies inside the requested bbox")
        if "curve_index" in spec:
            idx = int(spec["curve_index"])
            match = [c for c in curves if c["index"] == idx]
            if not match:
                raise PdfSupportError(f"curve_index {idx} not found among candidates")
            curve = match[0]
        else:
            curves.sort(key=lambda c: c["n_points"], reverse=True)
            curve = curves[0]
        pts = curve["points"]
        logged = [f"page {page_no}, curve {curve['index']}, {curve['n_points']} points"]

        xcal = spec.get("x_calibration")
        if xcal:
            m_x = (float(xcal["E2"]) - float(xcal["E1"])) / (float(xcal["x2"]) - float(xcal["x1"]))
            b_x = float(xcal["E1"]) - m_x * float(xcal["x1"])
            xticks = None
        else:
            xticks = _ticks_along(_words(kind, page), curve["bbox"], "x")
            fitx = _fit(xticks)
            if fitx is None:
                raise PdfSupportError(
                    "x-axis tick labels could not be parsed; supply x_calibration {x1,E1,x2,E2} "
                    "in the manifest (no potential scale is ever guessed)")
            m_x, b_x = fitx["m"], fitx["b"]
            logged.append(f"x calibration from {fitx['n_ticks']} ticks, max residual "
                          f"{fitx['max_residual']:.3g}")
        E = m_x * pts[:, 0] + b_x

        ycal = spec.get("y_calibration")
        pot_unit = spec.get("potential_unit", "V")
        cur_unit = spec.get("current_unit")
        if ycal:
            m_y = (float(ycal["I2"]) - float(ycal["I1"])) / (float(ycal["y2"]) - float(ycal["y1"]))
            b_y = float(ycal["I1"]) - m_y * float(ycal["y1"])
            yticks = None
        else:
            yticks = _ticks_along(_words(kind, page), curve["bbox"], "y")
            fity = _fit(yticks)
            if fity is None or not cur_unit:
                I_unitless = -pts[:, 1]          # page y grows downwards
                scale = 1.0
                if cur_unit:
                    scale = UNIT_SCALE.get(cur_unit, 1.0)
                from ..numerics import find_peaks  # local import, avoids cycle at module import
                I = I_unitless * scale
                logged.append("y-axis calibration unavailable: current kept in arbitrary axis units")
                unit_known = False
            else:
                m_y, b_y = fity["m"], fity["b"]
                I = (m_y * pts[:, 1] + b_y) * UNIT_SCALE.get(cur_unit, 1.0)
                logged.append(f"y calibration from {fity['n_ticks']} ticks, max residual "
                              f"{fity['max_residual']:.3g}")
                unit_known = True
        if spec.get("y_calibration") is not None:
            I = (m_y * pts[:, 1] + b_y) * UNIT_SCALE.get(cur_unit or "A", 1.0)
            unit_known = bool(cur_unit)
        if spec.get("current_sign") == "cathodic_positive":
            I = -I
        E = E * POTENTIAL_SCALE.get(pot_unit, 1.0)

        meta = SampleMeta(
            sample_id=str(spec.get("sample_id") or p.stem),
            family_id=spec.get("family_id"),
            composition_label=spec.get("composition_label"),
            composition_x=spec.get("composition_x"),
            composition_basis=spec.get("composition_basis"),
            composition=spec.get("composition") or {},
            scan_rate_V_s=spec.get("scan_rate_V_s"),
            temperature_K=spec.get("temperature_K"),
            reference_id=spec.get("reference_id"),
            source_type="pdf_vector",
            source_file=str(p),
            current_unit_known=unit_known,
            extra={"pdf_page": page_no, "pdf_curve_index": curve["index"]},
        )
        return CVTrace(meta=meta, potential_V=E, current_A=I, time_s=None, cycle_id=None,
                       input_log=logged)
    finally:
        _close(doc)
