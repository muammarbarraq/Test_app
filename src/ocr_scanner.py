"""
Modul Pemindai Kamera Langsung: Pra-pemrosesan OpenCV, OCR Tanggal Kedaluwarsa (Tesseract + Regex ID/EN),
dan Pembacaan Barcode (pyzbar + OpenCV fallback).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

try:
    import pytesseract
    HAS_TESSERACT = True
except Exception:
    HAS_TESSERACT = False

try:
    from pyzbar.pyzbar import decode as pyzbar_decode
    HAS_PYZBAR = True
except Exception:
    HAS_PYZBAR = False


MONTH_MAP: Dict[str, int] = {
    # English
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
    # Indonesian
    "januari": 1, "februari": 2, "peb": 2, "pebruari": 2,
    "maret": 3, "mei": 5, "juni": 6, "juli": 7,
    "agu": 8, "agt": 8, "agustus": 8,
    "okt": 10, "oktober": 10,
    "nop": 11, "nopember": 11,
    "des": 12, "desember": 12,
}

EXPIRY_KEYWORDS = re.compile(
    r"(?:exp(?:iry|ires|iration)?|best\s*before|use\s*by|bb|bbd|ed|e\.d\.|"
    r"baik\s*digunakan\s*sebelum|kadaluarsa|kedaluwarsa|tgl\s*exp|exp\s*date)",
    re.IGNORECASE,
)
MFG_KEYWORDS = re.compile(
    r"(?:mfg|mfd|prod(?:uction)?|prd|tgl\s*produksi|diproduksi)",
    re.IGNORECASE,
)


@dataclass
class ScanResult:
    barcodes: List[Dict[str, str]] = field(default_factory=list)
    raw_ocr_text: str = ""
    expiry_date: Optional[date] = None
    manufacture_date: Optional[date] = None
    all_detected_dates: List[Dict[str, Any]] = field(default_factory=list)
    preprocessed_preview: Optional[np.ndarray] = None
    notes: List[str] = field(default_factory=list)


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    rgb = np.array(img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def deskew_image(gray: np.ndarray) -> np.ndarray:
    """Koreksi kemiringan kecil pada teks label kemasan menggunakan minAreaRect."""
    try:
        edges = cv2.Canny(gray, 50, 150)
        coords = np.column_stack(np.where(edges > 0))
        if len(coords) < 50:
            return gray
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        if abs(angle) < 0.5 or abs(angle) > 15.0:
            return gray
        h, w = gray.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    except Exception:
        return gray


def preprocess_for_ocr(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pipeline pra-pemrosesan OpenCV:
    1. Upscaling jika resolusi kecil agar karakter tipis terbaca.
    2. Grayscale + CLAHE contrast enhancement.
    3. Deskewing ringan + denoising bilateral.
    4. Adaptive thresholding (Gaussian) untuk menonjolkan teks EXP pada kemasan mengilap.
    Mengembalikan (enhanced_gray, adaptive_binary).
    """
    h, w = bgr.shape[:2]
    if max(h, w) < 900:
        scale = 900.0 / max(h, w)
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    enhanced = deskew_image(enhanced)
    denoised = cv2.bilateralFilter(enhanced, 5, 50, 50)
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )
    return enhanced, binary


def decode_barcodes(bgr: np.ndarray) -> List[Dict[str, str]]:
    """Membaca barcode kemasan menggunakan pyzbar (utama) + OpenCV BarcodeDetector (fallback)."""
    found: Dict[str, Dict[str, str]] = {}

    if HAS_PYZBAR:
        for variant in (bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)):
            try:
                for obj in pyzbar_decode(variant):
                    code = obj.data.decode("utf-8", errors="ignore").strip()
                    if code and code not in found:
                        found[code] = {"code": code, "type": str(obj.type), "engine": "pyzbar"}
            except Exception:
                pass

    if not found and hasattr(cv2, "barcode") and hasattr(cv2.barcode, "BarcodeDetector"):
        try:
            det = cv2.barcode.BarcodeDetector()
            res = det.detectAndDecodeMulti(bgr)
            if isinstance(res, tuple) and len(res) >= 2 and res[0]:
                decoded_list = res[1]
                types_list = res[2] if len(res) > 2 else [""] * len(decoded_list)
                for code, btype in zip(decoded_list, types_list):
                    code = str(code).strip()
                    if code and code not in found:
                        found[code] = {"code": code, "type": str(btype), "engine": "opencv"}
        except Exception:
            pass

    return list(found.values())


def _safe_date(y: int, m: int, d: int) -> Optional[date]:
    if y < 100:
        y += 2000
    if not (2015 <= y <= 2045 and 1 <= m <= 12):
        return None
    # Clamp day to last valid day of month
    for day in (d, 28):
        try:
            return date(y, m, min(day, 31))
        except ValueError:
            continue
    return None


def _last_day_of_month(y: int, m: int) -> date:
    if m == 12:
        return date(y, 12, 31)
    return date(y, m + 1, 1) - (date(2000, 1, 2) - date(2000, 1, 1))


def parse_dates_from_text(text: str) -> Tuple[Optional[date], Optional[date], List[Dict[str, Any]]]:
    """
    Regex parser cerdas untuk format tanggal kedaluwarsa & produksi (EN & ID):
    - DD/MM/YYYY, DD-MM-YYYY, DD.MM.YY
    - YYYY-MM-DD, YYYY/MM/DD
    - DD MMM YYYY / DD MMMM YYYY (mis. 15 DES 2027, 05 Aug 2026)
    - MM/YYYY atau MMM YYYY (mis. EXP 12/2027, BB AGUSTUS 2027 -> hari terakhir bulan)
    """
    candidates: List[Dict[str, Any]] = []
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    month_names_pat = "|".join(sorted(MONTH_MAP.keys(), key=len, reverse=True))

    patterns = [
        # YYYY-MM-DD or YYYY/MM/DD
        ("ymd", re.compile(r"\b(20\d{2})[-/.](0?[1-9]|1[0-2])[-/.](0?[1-9]|[12]\d|3[01])\b")),
        # DD/MM/YYYY or DD-MM-YY
        ("dmy", re.compile(r"\b(0?[1-9]|[12]\d|3[01])[-/.\s](0?[1-9]|1[0-2])[-/.\s](20\d{2}|\d{2})\b")),
        # DD MMM YYYY
        ("d_mon_y", re.compile(rf"\b(0?[1-9]|[12]\d|3[01])[-/.\s]+({month_names_pat})\.?[-/.\s]+(20\d{{2}}|\d{{2}})\b", re.IGNORECASE)),
        # MMM DD, YYYY
        ("mon_d_y", re.compile(rf"\b({month_names_pat})\.?[-/.\s]+(0?[1-9]|[12]\d|3[01]),?[-/.\s]+(20\d{{2}}|\d{{2}})\b", re.IGNORECASE)),
        # MMM YYYY
        ("mon_y", re.compile(rf"\b({month_names_pat})\.?[-/.\s]+(20\d{{2}}|\d{{2}})\b", re.IGNORECASE)),
        # MM/YYYY or MM-YY
        ("my", re.compile(r"\b(0?[1-9]|1[0-2])[-/.](20\d{2})\b")),
    ]

    seen_spans = set()
    for line_idx, line in enumerate(lines):
        has_exp_kw = bool(EXPIRY_KEYWORDS.search(line))
        has_mfg_kw = bool(MFG_KEYWORDS.search(line))
        for kind, pat in patterns:
            for m in pat.finditer(line):
                span_key = (line_idx, m.start(), m.end())
                # Skip overlapping shorter matches
                if any(line_idx == sk[0] and not (m.end() <= sk[1] or m.start() >= sk[2]) for sk in seen_spans):
                    continue
                parsed: Optional[date] = None
                if kind == "ymd":
                    parsed = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                elif kind == "dmy":
                    parsed = _safe_date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
                elif kind == "d_mon_y":
                    mon = MONTH_MAP.get(m.group(2).lower())
                    if mon:
                        parsed = _safe_date(int(m.group(3)), mon, int(m.group(1)))
                elif kind == "mon_d_y":
                    mon = MONTH_MAP.get(m.group(1).lower())
                    if mon:
                        parsed = _safe_date(int(m.group(3)), mon, int(m.group(2)))
                elif kind == "mon_y":
                    mon = MONTH_MAP.get(m.group(1).lower())
                    yr = int(m.group(2))
                    if yr < 100:
                        yr += 2000
                    if mon and 2015 <= yr <= 2045:
                        parsed = _last_day_of_month(yr, mon)
                elif kind == "my":
                    yr = int(m.group(2))
                    mon = int(m.group(1))
                    if 2015 <= yr <= 2045:
                        parsed = _last_day_of_month(yr, mon)

                if parsed:
                    seen_spans.add(span_key)
                    # Determine tag using local prefix before match
                    prefix = line[max(0, m.start() - 28):m.start()]
                    if EXPIRY_KEYWORDS.search(prefix):
                        tag = "EXP"
                    elif MFG_KEYWORDS.search(prefix):
                        tag = "MFG"
                    elif has_exp_kw and not has_mfg_kw:
                        tag = "EXP"
                    elif has_mfg_kw and not has_exp_kw:
                        tag = "MFG"
                    else:
                        tag = "UNKNOWN"
                    candidates.append({
                        "date": parsed,
                        "raw": m.group(0),
                        "tag": tag,
                        "line": line,
                    })

    exp_dates = [c["date"] for c in candidates if c["tag"] == "EXP"]
    mfg_dates = [c["date"] for c in candidates if c["tag"] == "MFG"]

    expiry_date: Optional[date] = max(exp_dates) if exp_dates else None
    mfg_date: Optional[date] = min(mfg_dates) if mfg_dates else None

    if expiry_date is None and candidates:
        # Jika tidak ada label eksplisit, tanggal paling akhir biasanya EXP
        all_d = sorted({c["date"] for c in candidates})
        expiry_date = all_d[-1]
        if len(all_d) >= 2 and mfg_date is None:
            mfg_date = all_d[0]

    return expiry_date, mfg_date, candidates


def scan_packaging_image(pil_image: Image.Image) -> ScanResult:
    """Jalankan alur lengkap: decode barcode + pra-pemrosesan OpenCV + Tesseract OCR + parser tanggal."""
    res = ScanResult()
    bgr = _pil_to_bgr(pil_image)

    res.barcodes = decode_barcodes(bgr)
    enhanced, binary = preprocess_for_ocr(bgr)
    res.preprocessed_preview = binary

    if not HAS_TESSERACT:
        res.notes.append("pytesseract tidak tersedia di lingkungan ini.")
        return res

    ocr_lang = "eng"
    try:
        available_langs = set(pytesseract.get_languages(config=""))
        if "ind" in available_langs:
            ocr_lang = "eng+ind"
    except Exception:
        pass

    texts: List[str] = []
    for img_var in (enhanced, binary):
        try:
            txt = pytesseract.image_to_string(img_var, lang=ocr_lang, config="--oem 3 --psm 6")
            if txt and txt.strip():
                texts.append(txt.strip())
        except Exception as exc:
            res.notes.append(f"OCR warning: {exc}")

    combined = "\n".join(texts)
    res.raw_ocr_text = combined
    exp_d, mfg_d, cands = parse_dates_from_text(combined)
    res.expiry_date = exp_d
    res.manufacture_date = mfg_d
    res.all_detected_dates = cands
    return res
