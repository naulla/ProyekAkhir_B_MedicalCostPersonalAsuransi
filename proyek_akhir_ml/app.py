import base64
import html
import json
import math
from io import StringIO
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Semua berkas dicari relatif terhadap app.py, bukan folder kerja. Di Streamlit
# Community Cloud folder kerja adalah akar repo, sehingga 'model_terpilih.joblib'
# tanpa awalan folder tidak akan ditemukan.
FOLDER = Path(__file__).parent

# Angka tolok ukur (model yang selalu menjawab "bukan perokok"), dari README.
TOLOK_MACRO_F1 = 0.4429
TOLOK_AKURASI = 0.7948

LABEL_SEX = {"female": "Perempuan", "male": "Laki-laki"}
LABEL_SEX_SEG = {"male": "Male ♂", "female": "Female ♀"}
LABEL_REGION = {
    "northeast": "Northeast (timur laut)",
    "northwest": "Northwest (barat laut)",
    "southeast": "Southeast (tenggara)",
    "southwest": "Southwest (barat daya)",
}

# Contoh isian untuk mode "Ketik Manual" (urutan kolom mengikuti metadata).
CONTOH_MANUAL = {
    "age": [35, 42, 29],
    "sex": ["male", "female", "male"],
    "bmi": [30.0, 28.4, 25.6],
    "children": [0, 2, 1],
    "region": ["northeast", "southwest", "southeast"],
}

# Sidebar bawaan Streamlit sengaja TIDAK dipakai. Ia otomatis tertutup di layar
# sempit dan tombol bukanya ikut hilang saat header disembunyikan, sehingga menu
# "tidak muncul". Sebagai gantinya navigasi dibuat sendiri (lihat render_nav):
# rel di kiri pada desktop/tablet, dan bilah tab di bawah pada ponsel.
st.set_page_config(
    page_title="Prediksi Status Perokok",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.session_state.setdefault("mode", "full")  # 'full' = Full Color, 'clean' = Clean
st.session_state.setdefault("halaman", "prediksi")
MODE = st.session_state["mode"]
HALAMAN = st.session_state["halaman"]

# --------------------------------------------------------------------------
# Token desain. Nilainya diambil dari desain Figma: mode Clean (putih/abu,
# font Inter) dan mode Full Color (gradien pastel pink, font Playfair Display).
# Ukuran (jarak, tinggi, ilustrasi) sengaja TIDAK ada di sini supaya sama di
# kedua mode; semuanya ada di blok :root pada CSS di bawah.
# --------------------------------------------------------------------------
CLEAN = {
    "page": "#f6f7f9",
    "side": "#ffffff", "side-b": "1px solid #e2e5ea",
    "nav-txt": "#697180", "nav-bg-on": "#f7eaf0", "nav-txt-on": "#903750",
    "nav-sh-on": "none", "nav-b-on": "1px solid transparent", "nav-r": "12px",
    "side-foot": "#697180",
    "disp": "'Inter', system-ui, sans-serif", "disp-w": "700",
    "title": "#202532", "body": "#414957", "muted": "#697180",
    "acc": "#963d59", "eyebrow": "#697180",
    "bar-bg": "#ffffff", "bar-b": "1px solid #e2e5ea", "bar-title": "#414957",
    "bar-ico": "#903750",
    "c-form": "#ffffff", "c-form-b": "1px solid #e2e5ea", "c-form-r": "12px",
    "c-hasil": "#ffffff", "c-hasil-b": "1px solid #e2e5ea", "c-hasil-r": "12px",
    "c-mini": "#ffffff", "c-mini-b": "1px solid #e2e5ea", "c-mini-r": "12px",
    "c-format": "#ffffff", "c-format-b": "1px solid #e2e5ea", "c-format-r": "12px",
    "c-tabel": "#ffffff", "c-tabel-b": "1px solid #e2e5ea", "c-tabel-r": "12px",
    "c-metode": "#ffffff", "c-metode-b": "1px solid #e2e5ea", "c-metode-r": "12px",
    "c-sh": "none",
    "note-bg": "#f4f5f7", "note-b": "1px solid transparent", "note-r": "8px",
    "note-t": "#626c7b",
    "ibox-bg": "#ffffff", "ibox-b": "1px solid #e2e5ea", "ibox-r": "8px",
    "m1": "#ffffff", "m2": "#ffffff", "m3": "#ffffff", "m4": "#ffffff",
    "m-b": "1px solid #e2e5ea", "m-r": "12px", "m-sh": "none",
    "m-txt": "#414957", "m-val": "#202532", "m-val-t": "#202532",
    "mt-total": "#ffffff", "mt-total-b": "1px solid #e2e5ea",
    "mt-ok": "#eef6f1", "mt-ok-b": "1px solid #cfe5d9", "mt-ok-t": "#25724e",
    "mt-yes": "#fbeef2", "mt-yes-b": "1px solid #efd3dc", "mt-yes-t": "#963d59",
    "in-bg": "#ffffff", "in-b": "1px solid #e2e5ea", "in-r": "8px",
    "seg-on": "#963d59", "seg-on-b": "1px solid #963d59", "seg-on-sh": "none",
    "seg-off": "#ffffff", "seg-off-b": "1px solid #e2e5ea", "seg-r": "8px",
    "seg-off-t": "#414957", "seg-on-t": "#ffffff",
    "btn": "#963d59", "btn-b": "1px solid #963d59", "btn-t": "#ffffff",
    "btn-sh": "none", "btn-r": "8px", "btn-h": "#80283f",
    "btn2": "#ffffff", "btn2-b": "1px solid #e2e5ea", "btn2-t": "#414957",
    "btn2-r": "8px", "btn2-h": "#f4f5f7",
    "pill-ok": "#e8f4ee", "pill-ok-b": "1px solid #cfe5d9", "pill-ok-t": "#25724e",
    "pill-yes": "#fbeef2", "pill-yes-b": "1px solid #efd3dc", "pill-yes-t": "#963d59",
    "pill-r": "8px", "pill-sh": "none",
    "bar-track": "#eceff2", "bar-ok": "#3f8a62", "bar-yes": "#963d59",
    "th-bg": "#eef0f3", "th-b": "1px solid transparent", "th-t": "#414957",
    "r1-bg": "transparent", "r1-b": "1px solid transparent",
    "r2-bg": "#f8f9fb", "r2-b": "1px solid transparent",
    "row-r": "0px", "row-gap": "0px",
    "td-ok": "#25724e", "td-yes": "#963d59",
    "chip-bg": "#ffffff", "chip-b": "1px solid #e2e5ea", "chip-t": "#697180",
    "mode-bg": "#f3f4f6", "mode-b": "1px solid #dce0e6", "mode-on": "#414956",
    "mode-ico": "#697180", "mode-label": "#4b5563",
    "drop-bg": "#fafbfc", "drop-b": "1px dashed #c9ced7", "drop-r": "12px",
    "drop-t": "#414957",
    "code-bg": "#f1f2f4", "code-b": "1px solid transparent", "code-t": "#414957",
    "len-bg": "#f7eaf0", "len-b": "1px solid #e2e5ea", "len-r": "8px",
    "foot": "#697180",
    "logo-bg": "linear-gradient(135deg, #f3b6c3, #c8506c)",
}

FULL = {
    "page": "linear-gradient(127.5deg, #fbd0d6 0%, #fce4e0 100%)",
    "side": "linear-gradient(94.2deg, #a45153 0%, #8a3d4b 100%)",
    "side-b": "none",
    "nav-txt": "#ffe9e8",
    "nav-bg-on": "linear-gradient(117.7deg, #ffe4e4 0%, #f5b5be 100%)",
    "nav-txt-on": "#80283f", "nav-sh-on": "0 5px 10px rgba(100, 42, 55, .36)",
    "nav-b-on": "1px solid #ffdfdd", "nav-r": "18px",
    "side-foot": "#ffe9e8",
    "disp": "'Playfair Display', Georgia, serif", "disp-w": "700",
    "title": "#80283f", "body": "#301923", "muted": "#714451",
    "acc": "#8d324a", "eyebrow": "#80283f",
    "bar-bg": "transparent", "bar-b": "1px solid transparent",
    "bar-title": "#80283f", "bar-ico": "#80283f",
    "c-form": "linear-gradient(113.5deg, #fff7eb 0%, #f7dbd6 100%)",
    "c-form-b": "2px solid #b65364", "c-form-r": "22px",
    "c-hasil": "linear-gradient(120.5deg, #f7dadf 0%, #ecc0c7 100%)",
    "c-hasil-b": "1px solid #f5ccd3", "c-hasil-r": "23px",
    "c-mini": "linear-gradient(156.4deg, #fff1df 0%, #f7d4cc 100%)",
    "c-mini-b": "1px solid #f7d8ca", "c-mini-r": "17px",
    "c-format": "linear-gradient(105.4deg, #f9e2e7 0%, #f4ccd2 100%)",
    "c-format-b": "1px solid #e4adba", "c-format-r": "21px",
    "c-tabel": "linear-gradient(142.6deg, #fff7ed 0%, #f9e2df 100%)",
    "c-tabel-b": "1px solid #dca7ae", "c-tabel-r": "22px",
    "c-metode": "linear-gradient(120.4deg, #fff5eb 0%, #fae1dd 100%)",
    "c-metode-b": "1px solid #d7a0aa", "c-metode-r": "23px",
    "c-sh": "0 8px 14px rgba(129, 57, 74, .23)",
    "note-bg": "#ffe5e6", "note-b": "1px solid #f6cdd2", "note-r": "13px",
    "note-t": "#301923",
    "ibox-bg": "#ffe5e6", "ibox-b": "1px solid #f9d6da", "ibox-r": "10px",
    "m1": "linear-gradient(114.4deg, #fff7e6 0%, #f8e3cd 100%)",
    "m2": "linear-gradient(114.4deg, #e6e5ff 0%, #fabfcb 100%)",
    "m3": "linear-gradient(114.4deg, #f6c1ef 0%, #ffd39c 100%)",
    "m4": "linear-gradient(114.4deg, #eadbfb 0%, #fff0d8 100%)",
    "m-b": "1px solid #ffefe6", "m-r": "16px",
    "m-sh": "0 8px 14px rgba(129, 57, 74, .23)",
    "m-txt": "#301923", "m-val": "#301923", "m-val-t": "#80283f",
    "mt-total": "linear-gradient(145.3deg, #fff4e2 0%, #f9decc 100%)",
    "mt-total-b": "1px solid #fff0eb",
    "mt-ok": "linear-gradient(145.3deg, #fce1e4 0%, #f5c4d0 100%)",
    "mt-ok-b": "1px solid #fff0eb", "mt-ok-t": "#80283f",
    "mt-yes": "linear-gradient(145.3deg, #f5c6e7 0%, #ffd99e 100%)",
    "mt-yes-b": "1px solid #fff0eb", "mt-yes-t": "#80283f",
    "in-bg": "linear-gradient(156.8deg, #fffdf9 0%, #fff0ec 100%)",
    "in-b": "1px solid #d7a2ab", "in-r": "9px",
    "seg-on": "linear-gradient(133.6deg, #a7465c 0%, #8c344d 100%)",
    "seg-on-b": "1px solid #963d55", "seg-on-sh": "0 8px 14px rgba(129, 57, 74, .23)",
    "seg-off": "#ffe8e6", "seg-off-b": "1px solid #daa2ad", "seg-r": "999px",
    "seg-off-t": "#80283f", "seg-on-t": "#fff8f8",
    "btn": "linear-gradient(145deg, #ab4960 0%, #8d324a 100%)",
    "btn-b": "1px solid #a0455d", "btn-t": "#fff8f8",
    "btn-sh": "0 8px 14px rgba(129, 57, 74, .23)", "btn-r": "999px",
    "btn-h": "linear-gradient(145deg, #9c3f56 0%, #7d2a40 100%)",
    "btn2": "#ffe8e6", "btn2-b": "1px solid #daa2ad", "btn2-t": "#80283f",
    "btn2-r": "999px", "btn2-h": "#ffd9d6",
    "pill-ok": "linear-gradient(156.5deg, #ab4960 0%, #8d324a 100%)",
    "pill-ok-b": "1px solid #ce7185", "pill-ok-t": "#fff8f8",
    "pill-yes": "linear-gradient(156.5deg, #c2475a 0%, #8f2438 100%)",
    "pill-yes-b": "1px solid #d9808f", "pill-yes-t": "#fff8f8",
    "pill-r": "28px", "pill-sh": "0 8px 14px rgba(129, 57, 74, .23)",
    "bar-track": "#fff6f6",
    "bar-ok": "linear-gradient(90deg, #ab4960, #8d324a)",
    "bar-yes": "linear-gradient(90deg, #c2475a, #8f2438)",
    "th-bg": "#f6dadc", "th-b": "1px solid #f2ced2", "th-t": "#80283f",
    "r1-bg": "#fff6f0", "r1-b": "1px solid #f5dbd7",
    "r2-bg": "#f6dadc", "r2-b": "1px solid #f2ced2",
    "row-r": "8px", "row-gap": "8px",
    "td-ok": "#80283f", "td-yes": "#80283f",
    "chip-bg": "#ffebeb", "chip-b": "1px solid #e7b8bf", "chip-t": "#80283f",
    "mode-bg": "#ffe8e8", "mode-b": "1px solid #cc8f9c", "mode-on": "#8d324a",
    "mode-ico": "#80283f", "mode-label": "#301923",
    "drop-bg": "#fff8f3", "drop-b": "1px solid #d7a0aa", "drop-r": "18px",
    "drop-t": "#80283f",
    "code-bg": "#fffaf6", "code-b": "1px solid #ecc6cb", "code-t": "#80283f",
    "len-bg": "#ffefe8", "len-b": "1px solid #e9b8bd", "len-r": "13px",
    "foot": "#80283f",
    "logo-bg": "linear-gradient(135deg, #f3b6c3, #c8506c)",
}
TOKEN = FULL if MODE == "full" else CLEAN
ROOT = ":root{" + ";".join(f"--{k}:{v}" for k, v in TOKEN.items()) + "}"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@700&family=Roboto+Mono:wght@400&display=swap');
__ROOT__

/* ------------------------------------------------------------------
   Ukuran dasar. Satu sumber untuk semua halaman dan kedua mode, supaya
   jarak, tinggi kartu, dan ilustrasi selalu seragam. Ada tiga titik ubah:
   desktop (>900px), tablet (641-900px), ponsel (<=640px).
   ------------------------------------------------------------------ */
:root {
  --rail: 132px;          /* lebar rel navigasi kiri */
  --rail-btn: 108px;      /* lebar tombol di dalam rel */
  --nav-h: 0px;           /* tinggi bilah tab bawah (hanya ponsel) */
  --gut: clamp(16px, 2.6vw, 39px);
  --bar-h: 79px;
  --metrik-h: 96px;
  --pad: 22px;
  --ilus-w: clamp(104px, 13vw, 170px);
  --ilus-h: calc(var(--ilus-w) * .93);
  --safe-b: env(safe-area-inset-bottom, 0px);
}
@media (max-width: 900px) {
  :root { --rail: 88px; --rail-btn: 76px; --pad: 18px; }
}
@media (max-width: 640px) {
  :root { --rail: 0px; --nav-h: 64px; --bar-h: 60px; --pad: 16px; --metrik-h: 88px; }
}

/* ------------------------------------------------------------- dasar */
html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp button, .stApp input,
.stApp textarea, .stApp [data-baseweb="select"] div, .stApp small {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp { background: var(--page); color: var(--body); }
header[data-testid="stHeader"], footer, #MainMenu { display: none !important; }
/* sidebar bawaan tidak dipakai; pastikan tidak ada sisa ruang kosong */
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none !important; }
[data-testid="stMain"] { background: transparent; }
[data-testid="stMainBlockContainer"] {
  max-width: none;
  padding: 0 var(--gut) 16px calc(var(--rail) + var(--gut)) !important;
}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding-bottom: calc(var(--nav-h) + var(--safe-b) + 28px) !important; }
}

/* ----------------------------------------------- navigasi (rel / tab) */
.st-key-rail {
  position: fixed; top: 0; left: 0; bottom: 0; width: var(--rail); z-index: 1000;
  background: var(--side); border-right: var(--side-b);
  display: flex; flex-direction: column; align-items: center; gap: 12px;
  padding: 12px 0; box-sizing: border-box; overflow-x: hidden; overflow-y: auto;
}
/* pembungkus rel tidak boleh memakan ruang di alur halaman */
[data-testid="stLayoutWrapper"]:has(> .st-key-rail) { position: static; height: 0; min-height: 0; margin: 0; padding: 0; }
.st-key-rail > [data-testid="stLayoutWrapper"] { width: 100%; }
.st-key-rail_logo, .st-key-rail_nav, .st-key-rail_bawah { align-items: center; }
.st-key-rail_nav { gap: 12px; }
.st-key-rail_bawah { gap: 6px; }
.st-key-rail > [data-testid="stLayoutWrapper"]:has(> .st-key-rail_bawah) { margin-top: auto; }
.st-key-rail_nav [data-testid="stElementContainer"], .st-key-rail_nav [data-testid="stButton"] { width: var(--rail-btn); }

.logo { color: #fff;
  width: 64px; height: 62px; border-radius: 20px; margin: 13px auto 8px; overflow: hidden;
  display: flex; align-items: center; justify-content: center; font-size: 2rem;
  background: var(--logo-bg); box-shadow: 0 4px 10px rgba(100, 42, 55, .25);
}
.logo img, .paru img { width: 100%; height: 100%; object-fit: cover; }
.paru {
  width: 48px; height: 43px; border-radius: 16px; overflow: hidden; margin: 0 auto 6px;
  display: flex; align-items: center; justify-content: center; font-size: 1.5rem;
  background: var(--logo-bg);
}
.inf { text-align: center; font-size: 11px; font-weight: 700; color: var(--side-foot); }

.stApp .st-key-rail button {
  width: var(--rail-btn); height: 88px; min-height: 0; padding: 5px; border-radius: var(--nav-r);
  background: transparent; border: 1px solid transparent; box-shadow: none;
  color: var(--nav-txt); display: flex; flex-direction: column; align-items: center;
  justify-content: center; margin: 0 auto;
}
.stApp .st-key-rail button > div,
.stApp .st-key-rail button span[data-has-shortcut] {
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 4px; width: 100%;
}
.stApp .st-key-rail button p,
.stApp .st-key-rail button [data-testid="stMarkdownContainer"] p {
  font-size: 14px; font-weight: 500; line-height: 1.2; color: inherit !important; text-align: center;
}
.stApp .st-key-rail button [data-testid="stIconMaterial"] { font-size: 26px; color: inherit; margin: 0; }
.stApp .st-key-rail button:hover { background: rgba(255, 255, 255, .12); color: var(--nav-txt); border-color: transparent; }
.stApp .st-key-rail button[data-testid="stBaseButton-primary"] {
  background: var(--nav-bg-on); color: var(--nav-txt-on); border: var(--nav-b-on); box-shadow: var(--nav-sh-on);
}
.stApp .st-key-rail button[data-testid="stBaseButton-primary"]:hover { color: var(--nav-txt-on); background: var(--nav-bg-on); }

@media (max-width: 900px) {
  .stApp .st-key-rail button { height: 76px; }
  .stApp .st-key-rail button p { font-size: 11.5px; }
  .stApp .st-key-rail button [data-testid="stIconMaterial"] { font-size: 24px; }
  .logo { width: 52px; height: 50px; border-radius: 16px; margin: 8px auto 4px; }
  .paru { width: 40px; height: 36px; }
}
/* ponsel: rel menjadi bilah tab yang menempel di bawah layar */
@media (max-width: 640px) {
  .st-key-rail {
    top: auto; right: 0; width: 100%; height: calc(var(--nav-h) + var(--safe-b));
    flex-direction: row; gap: 0; padding: 6px 8px var(--safe-b);
    border-right: 0; border-top: var(--side-b); overflow: hidden;
    box-shadow: 0 -4px 16px rgba(60, 20, 30, .14);
  }
  .st-key-rail_logo, .st-key-rail_bawah,
  .st-key-rail > [data-testid="stLayoutWrapper"]:has(> .st-key-rail_logo),
  .st-key-rail > [data-testid="stLayoutWrapper"]:has(> .st-key-rail_bawah) { display: none !important; }
  .st-key-rail > [data-testid="stLayoutWrapper"]:has(> .st-key-rail_nav) { flex: 1; width: 100%; }
  .st-key-rail_nav { flex-direction: row !important; flex-wrap: nowrap !important; width: 100%; gap: 4px; }
  .st-key-rail_nav > [data-testid="stElementContainer"],
  .st-key-rail_nav [data-testid="stButton"] { flex: 1 1 0; width: auto !important; min-width: 0; }
  .stApp .st-key-rail button { width: 100%; height: 52px; padding: 2px; }
  .stApp .st-key-rail button p { font-size: 11px; }
  .stApp .st-key-rail button > div,
  .stApp .st-key-rail button span[data-has-shortcut] { gap: 2px; }
}

/* --------------------------------------------------- bilah aplikasi */
.st-key-appbar {
  flex-wrap: nowrap !important; justify-content: space-between; align-items: center; gap: 8px;
  background: var(--bar-bg); border-bottom: var(--bar-b);
  margin: 0 calc(-1 * var(--gut)) 14px calc(-1 * (var(--gut) + var(--rail)));
  padding: 0 var(--gut) 0 calc(var(--gut) + var(--rail));
  width: calc(100% + 2 * var(--gut) + var(--rail)) !important; max-width: none;
  min-height: var(--bar-h); box-sizing: border-box;
}
.st-key-appbar > [data-testid="stElementContainer"] { flex: 1 1 auto; min-width: 0; width: auto; }
.st-key-appbar > [data-testid="stLayoutWrapper"] { flex: 0 0 auto; width: auto !important; }
.judul-bar { display: flex; align-items: center; gap: 12px; min-height: var(--bar-h); }
.judul-bar .ikon { font-size: 1.5rem; color: var(--bar-ico); display: flex; }
.judul-bar .t { font-family: var(--disp); font-weight: var(--disp-w); font-size: clamp(1.05rem, 2.4vw, 1.35rem); color: var(--bar-title); letter-spacing: -.01em; white-space: nowrap; }
.judul-bar .k { flex: 1; text-align: center; font-weight: 500; font-size: .95rem; color: var(--body); }
.mode-label { font-size: .88rem; font-weight: 500; color: var(--mode-label); }
.st-key-modewrap { display: flex !important; flex-direction: row !important; flex-wrap: nowrap !important; align-items: center; justify-content: flex-end; gap: 10px; }
.st-key-modewrap > [data-testid="stElementContainer"], .st-key-modewrap > [data-testid="stLayoutWrapper"] { width: auto !important; flex: 0 0 auto; }
.st-key-modebox {
  display: flex !important; flex-direction: row !important; flex-wrap: nowrap !important;
  background: var(--mode-bg); border: var(--mode-b); border-radius: 12px; padding: 4px; gap: 4px;
  width: fit-content !important;
}
.st-key-modebox > [data-testid="stLayoutWrapper"] { width: 32px !important; flex: 0 0 32px; }
.stApp .st-key-modebox button, .stApp .st-key-modebox button * { color: var(--mode-ico) !important; }
.stApp .st-key-mode_on button, .stApp .st-key-mode_on button * { color: #ffffff !important; }
.stApp .st-key-modebox button { width: 32px; height: 32px; min-height: 32px; padding: 0; border-radius: 8px; background: transparent; border: 0; box-shadow: none; color: var(--mode-ico); }
.st-key-modebox button p { font-size: 0; }
.st-key-modebox button span[data-has-shortcut] { gap: 0; }
.st-key-modebox [data-testid="stIconMaterial"] { font-size: 19px; }
.stApp .st-key-mode_on button { background: var(--mode-on); color: #fff; }
@media (max-width: 1100px) { .judul-bar .k { display: none; } }
@media (max-width: 640px) { .mode-label { display: none; } .judul-bar .ikon svg { width: 20px; height: 20px; } }

/* ------------------------------------------------------------ judul */
.eyebrow { font-size: 12px; font-weight: 700; text-transform: uppercase; color: var(--eyebrow); margin-bottom: 2px; }
.h-halaman { font-family: var(--disp); font-weight: var(--disp-w); font-size: clamp(1.75rem, 3.4vw, 2.35rem); color: var(--title); letter-spacing: -.02em; line-height: 1.15; margin: 0 0 .35rem 0; }
.sub-halaman { font-size: clamp(1rem, 1.6vw, 1.15rem); color: var(--body); margin: 0 0 .8rem 0; max-width: 36rem; }
.h-kartu { font-family: var(--disp); font-weight: var(--disp-w); font-size: clamp(1.25rem, 2vw, 1.5rem); color: var(--title); letter-spacing: -.01em; margin: 0 0 .4rem 0; }
.teks { font-size: 1rem; color: var(--body); margin: 0 0 .9rem 0; }

/* ---------------------------------------------------- kartu metrik */
.metrik {
  min-height: var(--metrik-h); box-sizing: border-box; border: var(--m-b); border-radius: var(--m-r); box-shadow: var(--m-sh);
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 4px;
  color: var(--m-txt); padding: 10px;
}
.metrik.m1 { background: var(--m1); } .metrik.m2 { background: var(--m2); }
.metrik.m3 { background: var(--m3); } .metrik.m4 { background: var(--m4); }
.metrik .nama { font-size: 1rem; font-weight: 500; text-align: center; }
.metrik .nilai { font-size: clamp(1.4rem, 2.2vw, 1.7rem); font-weight: 700; color: var(--m-val); line-height: 1.2; }
.metrik .kecil { font-size: .92rem; font-weight: 700; text-align: center; }
.metrik.t, .metrik.b { align-items: flex-start; justify-content: flex-start; padding: 14px 18px; margin-bottom: 12px; }
.metrik.t .nilai { color: var(--m-val-t); }
.metrik.t .delta { font-size: .75rem; color: var(--muted); }
.metrik.b.total { background: var(--mt-total); border: var(--mt-total-b); }
.metrik.b.ok { background: var(--mt-ok); border: var(--mt-ok-b); color: var(--mt-ok-t); }
.metrik.b.ok .nilai { color: var(--mt-ok-t); }
.metrik.b.yes { background: var(--mt-yes); border: var(--mt-yes-b); color: var(--mt-yes-t); }
.metrik.b.yes .nilai { color: var(--mt-yes-t); }
.st-key-btn_data_uji, .st-key-btn_data_uji [data-testid="stButton"] { width: 100%; }
.st-key-btn_data_uji button {
  height: var(--metrik-h); min-height: var(--metrik-h); width: 100%; background: var(--m4) !important; border: var(--m-b) !important; border-radius: var(--m-r) !important;
  box-shadow: var(--m-sh) !important; color: var(--m-txt); flex-direction: column; justify-content: center; gap: 2px;
}
.st-key-btn_data_uji button::before { content: "Data Uji"; display: block; font-size: 1rem; font-weight: 500; color: var(--m-txt); }
.st-key-btn_data_uji button p { font-size: .93rem; font-weight: 700; color: var(--m-txt); }
.st-key-btn_data_uji button:hover { filter: brightness(.98); color: var(--m-txt); }

/* empat metrik jadi 2 x 2 di tablet dan ponsel */
@media (max-width: 900px) {
  .st-key-metrik_row [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; row-gap: .5rem; }
  .st-key-metrik_row [data-testid="stColumn"], .st-key-metrik_row [data-testid="column"] {
    flex: 1 1 calc(50% - .5rem) !important; min-width: calc(50% - .5rem) !important; width: calc(50% - .5rem) !important;
  }
}

/* ---------------------------------------------------------- kartu */
[class*="st-key-kartu"] { box-shadow: var(--c-sh); }
.st-key-kartu_hasil { background: var(--c-hasil); border: var(--c-hasil-b); border-radius: var(--c-hasil-r); padding: var(--pad); }
.st-key-kartu_mini [data-testid="stMarkdownContainer"], .st-key-kartu_mini [data-testid="stMarkdown"] { overflow: visible; }
.st-key-kartu_mini { background: var(--c-mini); border: var(--c-mini-b); border-radius: var(--c-mini-r); padding: 14px; margin-top: 4px; }
.st-key-kartu_format { background: var(--c-format); border: var(--c-format-b); border-radius: var(--c-format-r); padding: var(--pad); }
.st-key-kartu_tabel { background: var(--c-tabel); border: var(--c-tabel-b); border-radius: var(--c-tabel-r); padding: var(--pad); }
.st-key-kartu_metode { background: var(--c-metode); border: var(--c-metode-b); border-radius: var(--c-metode-r); padding: var(--pad); }
.st-key-kartu_a, .st-key-kartu_b {
  background: var(--c-metode); border: var(--c-metode-b); border-radius: var(--c-metode-r);
  padding: var(--pad); min-height: 240px;
}
div[data-testid="stForm"] {
  background: var(--c-form); border: var(--c-form-b); border-radius: var(--c-form-r);
  box-shadow: var(--c-sh); padding: var(--pad); gap: .7rem;
}
.kartu-mini-isi { display: flex; align-items: center; gap: 13px; }
.kartu-mini-isi .ilus { width: 45px; height: 61px; border-radius: 12px; flex: none; font-size: 1.6rem; }
.kartu-mini-isi .judul { font-weight: 700; font-size: 1.05rem; color: var(--body); }
.kartu-mini-isi .isi { font-size: .78rem; color: var(--muted); line-height: 1.35; }

/* ------------------------------------------------------- formulir */
[data-testid="stWidgetLabel"] p { font-size: 14px; font-weight: 500; color: var(--body); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted); font-size: 12px; margin-top: -6px; }
[data-testid="stNumberInputContainer"], [data-testid="stSelectbox"] [data-baseweb="select"] > div {
  background: var(--in-bg) !important; border: var(--in-b) !important; border-radius: var(--in-r) !important;
  min-height: 40px; overflow: hidden;
}
[data-testid="stSelectbox"] > div[data-rac] {
  background: var(--in-bg) !important; border: var(--in-b) !important; border-radius: var(--in-r) !important;
  min-height: 40px; overflow: hidden;
}
[data-testid="stSelectbox"] > div[data-rac] * { background: transparent !important; }
[data-testid="stNumberInputContainer"] input, [data-testid="stSelectbox"] input {
  background: transparent !important; color: var(--body); font-weight: 500; font-size: 16px; /* 16px mencegah zoom otomatis di iOS */
}
[data-testid="stNumberInputContainer"] button { background: transparent !important; border: 0 !important; color: var(--muted); }
[data-testid="stNumberInputContainer"] button:hover { color: var(--acc); }
[data-testid="stNumberInputContainer"]:focus-within, [data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
  border-color: var(--acc) !important; box-shadow: 0 0 0 1px var(--acc);
}

/* radio jadi tombol segmen */
[data-testid="stRadio"] [role="radiogroup"] { gap: 8px; flex-wrap: wrap; }
[data-testid="stRadio"] label {
  background: var(--seg-off); border: var(--seg-off-b); border-radius: var(--seg-r);
  padding: 6px 20px; margin: 0; cursor: pointer; min-height: 38px; align-items: center; justify-content: center;
}
[data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
[data-testid="stRadio"] label[data-testid="stRadioOption"] > span { position: absolute; opacity: 0; }
[data-testid="stRadio"] label p { font-weight: 700; font-size: 15px; color: var(--seg-off-t); }
[data-testid="stRadio"] label:has(input:checked) { background: var(--seg-on); border: var(--seg-on-b); box-shadow: var(--seg-on-sh); }
[data-testid="stRadio"] label:has(input:checked) p { color: var(--seg-on-t); }
.label-kanan { text-align: right; font-size: 14px; font-weight: 500; color: var(--body); padding-top: .5rem; }
@media (max-width: 640px) { .label-kanan { display: none; } }

/* tombol */
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--btn); border: var(--btn-b); color: var(--btn-t); border-radius: var(--btn-r);
  min-height: 44px; font-weight: 700; box-shadow: var(--btn-sh);
}
button[data-testid="stBaseButton-primary"] p, button[data-testid="stBaseButton-primaryFormSubmit"] p { color: var(--btn-t); font-weight: 700; font-size: 15px; }
button[data-testid="stBaseButton-primaryFormSubmit"] { width: 100%; min-height: 46px; }
[data-testid="stFormSubmitButton"], div[class*="st-key-FormSubmitter"], div[class*="st-key-FormSubmitter"] > div { width: 100%; }
button[data-testid="stBaseButton-primary"]:hover, button[data-testid="stBaseButton-primaryFormSubmit"]:hover { background: var(--btn-h); border: var(--btn-b); color: var(--btn-t); }
button[data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button {
  background: var(--btn2); border: var(--btn2-b); color: var(--btn2-t); border-radius: var(--btn2-r);
  min-height: 44px; font-weight: 700;
}
button[data-testid="stBaseButton-secondary"] p, [data-testid="stDownloadButton"] button p { color: var(--btn2-t); font-weight: 700; font-size: 14px; }
button[data-testid="stBaseButton-secondary"]:hover, [data-testid="stDownloadButton"] button:hover { background: var(--btn2-h); border: var(--btn2-b); color: var(--btn2-t); }
.stApp button[data-testid="stBaseButton-secondary"]:focus, .stApp button[data-testid="stBaseButton-secondary"]:active,
.stApp [data-testid="stDownloadButton"] button:focus, .stApp [data-testid="stDownloadButton"] button:active {
  background: var(--btn2); border: var(--btn2-b); color: var(--btn2-t); box-shadow: none; outline: none;
}
.stApp button[data-testid="stBaseButton-secondary"]:focus p, .stApp button[data-testid="stBaseButton-secondary"]:active p { color: var(--btn2-t); }
.stApp button[data-testid="stBaseButton-primary"]:focus, .stApp button[data-testid="stBaseButton-primary"]:active { background: var(--btn); color: var(--btn-t); outline: none; }
.stApp button[data-testid^="stNumberInputStep"]:disabled { background: transparent !important; opacity: .35; }
.stApp button:disabled:not([data-testid^="stNumberInputStep"]) { background: #ebedf1 !important; color: #78818f !important; border-color: #e2e5ea !important; box-shadow: none !important; }
.stApp button:disabled:not([data-testid^="stNumberInputStep"]) p { color: #78818f !important; }
/* tombol navigasi dan mode punya gaya sendiri (lebih spesifik, di atas) */
.stApp .st-key-rail button[data-testid="stBaseButton-secondary"] { background: transparent; border: 1px solid transparent; min-height: 0; }
.stApp .st-key-rail button[data-testid="stBaseButton-secondary"]:hover { background: rgba(255, 255, 255, .12); }
.stApp .st-key-rail button[data-testid="stBaseButton-secondary"]:focus,
.stApp .st-key-rail button[data-testid="stBaseButton-secondary"]:active { background: transparent; box-shadow: none; }
.stApp .st-key-rail button[data-testid="stBaseButton-primary"] { min-height: 0; }
@media (max-width: 640px) {
  .stApp .st-key-rail button[data-testid="stBaseButton-secondary"],
  .stApp .st-key-rail button[data-testid="stBaseButton-primary"] { height: 52px; }
}

/* tombol tutup hasil */
.st-key-tutup_hasil button { width: 32px; min-height: 32px; height: 32px; padding: 0; background: #fff; border: var(--ibox-b); border-radius: 999px; box-shadow: none; }
.st-key-tutup_hasil button p { font-size: 13px; color: var(--title); }

/* segmen metode (Unggah File / Ketik Manual) */
.st-key-seg_metode { flex-wrap: wrap; }
.st-key-seg_metode button { min-height: 44px; border-radius: var(--btn-r); }
.st-key-seg_metode button[data-testid="stBaseButton-secondary"] { background: var(--btn2); border: var(--btn2-b); }
.st-key-aksi_hasil { flex-wrap: wrap; }

.stApp code { background: var(--code-bg); color: var(--code-t); border: var(--code-b); border-radius: 6px; padding: 1px 6px; font-family: 'Roboto Mono', monospace; }
.st-key-run_wrap { align-items: flex-end; }
.st-key-run_wrap [data-testid="stButton"] { display: flex; justify-content: flex-end; }
@media (max-width: 640px) {
  .st-key-run_wrap { align-items: stretch; }
  .st-key-run_wrap [data-testid="stButton"], .st-key-run_wrap button { width: 100%; }
}
.k1-note { font-size: .8rem; color: var(--muted); line-height: 1.35; margin-bottom: 6px; }

/* unggah berkas */
[data-testid="stFileUploaderDropzone"] {
  background: var(--drop-bg); border: var(--drop-b); border-radius: var(--drop-r);
  min-height: 170px; justify-content: center; flex-direction: column; gap: 6px;
}
[data-testid="stFileUploaderDropzoneInstructions"] { flex-direction: column; align-items: center; text-align: center; gap: 4px; }
[data-testid="stFileUploaderDropzoneInstructions"] svg { color: var(--acc); }
[data-testid="stFileUploaderDropzoneInstructions"] span { font-size: 0; }
[data-testid="stFileUploaderDropzoneInstructions"] span::before { content: "Seret file CSV ke sini"; font-size: 18px; font-weight: 700; color: var(--drop-t); }
[data-testid="stFileUploaderDropzoneInstructions"] small { display: none; }
[data-testid="stFileUploaderDropzoneInstructions"] { order: 1; }
[data-testid="stFileUploaderDropzoneInstructions"]::before { content: "⇪"; font-size: 2rem; color: var(--acc); line-height: 1; }
[data-testid="stFileUploaderDropzone"] button { order: 2; min-height: 36px; background: var(--btn2); border: var(--btn2-b); border-radius: var(--btn2-r); }
[data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploaderDropzone"] button * { font-size: 0 !important; }
[data-testid="stFileUploaderDropzone"] button svg { display: none; }
[data-testid="stFileUploaderDropzone"] button::after { content: "Pilih File"; font-size: 14px !important; font-weight: 700; color: var(--btn2-t); }
.st-key-siap_box {
  background: var(--drop-bg); border: var(--drop-b); border-radius: var(--drop-r); min-height: 178px;
  align-items: center; justify-content: center; gap: 6px; text-align: center; border-style: solid; padding: 14px;
}
.st-key-siap_box [data-testid="stElementContainer"] { width: auto; max-width: 100%; }
.siap .ck { font-size: 2rem; color: var(--acc); line-height: 1; }
.siap .nm { font-size: 1.15rem; font-weight: 700; color: var(--drop-t); word-break: break-all; }
.siap .ds { font-size: .95rem; color: var(--body); }
textarea { background: transparent !important; border-radius: 12px; font-family: 'Roboto Mono', ui-monospace, monospace; font-size: .9rem; color: var(--body); }
[data-testid="stTextArea"] [data-baseweb="textarea"] { background: var(--drop-bg); border: var(--drop-b); border-style: solid; border-radius: var(--drop-r); }

/* ----------------------------------------------------------- hasil */
.hasil-baris { display: flex; align-items: center; flex-wrap: wrap; gap: 18px 22px; min-height: 190px; }
.hasil-baris > div:not(.ilus) { flex: 1 1 200px; min-width: 0; }
.ilus {
  width: var(--ilus-w); height: var(--ilus-h); border-radius: 24px; flex: none;
  overflow: hidden; display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, #f6c9d3, #d98095); font-size: 3rem;
}
.ilus img { width: 100%; height: 100%; object-fit: cover; }
.kartu-mini-isi .ilus { width: 45px; height: 61px; }
.hasil-judul { font-size: clamp(1.2rem, 2vw, 1.45rem); font-weight: 700; color: var(--body); line-height: 1.25; margin-bottom: 8px; }
.hasil-teks { font-size: 1rem; color: var(--body); margin: 0; }
.hasil-kecil { font-size: 1.05rem; font-weight: 500; color: var(--body); margin-bottom: 4px; }
.pill { display: block; text-align: center; border-radius: var(--pill-r); padding: 4px 24px; font-size: clamp(1.4rem, 2.4vw, 1.85rem); font-weight: 800; margin-bottom: 10px; box-shadow: var(--pill-sh); }
.pill.tidak { background: var(--pill-ok); border: var(--pill-ok-b); color: var(--pill-ok-t); }
.pill.ya { background: var(--pill-yes); border: var(--pill-yes-b); color: var(--pill-yes-t); }
.skor { font-size: clamp(1.8rem, 3vw, 2.2rem); font-weight: 700; color: var(--body); line-height: 1.2; }
.bar { height: 9px; border-radius: 99px; background: var(--bar-track); overflow: hidden; margin-top: 4px; }
.bar > span { display: block; height: 100%; border-radius: 99px; }
.bar.tidak > span { background: var(--bar-ok); }
.bar.ya > span { background: var(--bar-yes); }
.ringkas { font-size: .9rem; color: var(--body); margin: 6px 0 10px; }
.catatan {
  display: flex; gap: 12px; align-items: center; background: var(--note-bg); border: var(--note-b);
  color: var(--note-t); border-radius: var(--note-r); padding: 12px 14px; font-size: 13px; margin-top: 10px;
}
.catatan .i { font-weight: 700; font-size: 1.3rem; line-height: 1; }
.judul-hasil { display: flex; align-items: center; gap: 11px; font-size: clamp(1.2rem, 2vw, 1.4rem); font-weight: 700; color: var(--title); }
.judul-hasil .kotak {
  width: 32px; height: 32px; flex: none; border: var(--ibox-b); border-radius: var(--ibox-r); background: var(--ibox-bg);
  display: flex; align-items: center; justify-content: center; font-size: .95rem;
}
.hasil-judul-tab { font-family: var(--disp); }

/* --------------------------------------------------- tabel hasil */
.tabel-bungkus { max-height: 440px; overflow: auto; -webkit-overflow-scrolling: touch; }
table.hasil { width: 100%; min-width: 560px; border-collapse: separate; border-spacing: 0 var(--row-gap); font-size: .9rem; }
table.hasil th {
  position: sticky; top: 0; background: var(--th-bg); color: var(--th-t); text-align: left; white-space: nowrap;
  font-weight: 700; padding: 8px 14px; border-top: var(--th-b); border-bottom: var(--th-b);
}
table.hasil th:first-child { border-left: var(--th-b); border-radius: var(--row-r) 0 0 var(--row-r); }
table.hasil th:last-child { border-right: var(--th-b); border-radius: 0 var(--row-r) var(--row-r) 0; }
table.hasil td, table.hasil th { border-left: 0; border-right: 0; }
table.hasil td { padding: 10px 14px; color: var(--body); background: var(--r1-bg); border-top: var(--r1-b); border-bottom: var(--r1-b); white-space: nowrap; }
table.hasil td:first-child { border-left: var(--r1-b); border-radius: var(--row-r) 0 0 var(--row-r); }
table.hasil td:last-child { border-right: var(--r1-b); border-radius: 0 var(--row-r) var(--row-r) 0; }
table.hasil tr:nth-child(even) td { background: var(--r2-bg); border-top: var(--r2-b); border-bottom: var(--r2-b); }
table.hasil tr:nth-child(even) td:first-child { border-left: var(--r2-b); }
table.hasil tr:nth-child(even) td:last-child { border-right: var(--r2-b); }
table.hasil td.ya { color: var(--td-yes); font-weight: 700; }
table.hasil td.tidak { color: var(--td-ok); font-weight: 700; }
.chip-tabel { font-size: 12px; font-weight: 700; text-transform: uppercase; color: var(--chip-t); background: var(--chip-bg); border: var(--chip-b); border-radius: 16px; padding: 6px 18px; white-space: nowrap; }
.baris-judul { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
.format-kode { background: var(--code-bg); border: var(--code-b); border-radius: 10px; padding: 10px 12px; font-family: 'Roboto Mono', monospace; font-size: .82rem; color: var(--code-t); margin: 10px 0 14px; overflow-x: auto; white-space: nowrap; }
.format-baris { display: flex; gap: 14px; font-size: .86rem; padding: 5px 0; color: var(--body); }
.format-baris code { width: 82px; flex: none; background: transparent; color: var(--muted); font-family: 'Roboto Mono', monospace; }
.lencana { width: 43px; height: 43px; border-radius: var(--len-r); background: var(--len-bg); border: var(--len-b); display: flex; align-items: center; justify-content: center; font-size: 1.2rem; margin-bottom: 12px; }
.kaki { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 6px 16px; color: var(--foot); font-size: .85rem; font-weight: 500; padding: 14px 4px 0; }
@media (max-width: 640px) { .kaki { flex-direction: column; font-size: .78rem; } }
</style>
""".replace("__ROOT__", ROOT)
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- bantu
@st.cache_resource
def muat_artefak():
    """Dimuat satu kali saja selama aplikasi hidup, bukan setiap interaksi."""
    model = joblib.load(FOLDER / "model_terpilih.joblib")
    with open(FOLDER / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


@st.cache_data(show_spinner=False)
def gambar_uri(nama):
    """Ilustrasi opsional dari folder aset/ (diekspor dari Figma). None bila tidak ada."""
    tipe = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
            "webp": "image/webp", "svg": "image/svg+xml"}
    for ekstensi, mime in tipe.items():
        p = FOLDER / "aset" / f"{nama}.{ekstensi}"
        if p.exists():
            return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()
    return None


def ilustrasi(nama, cadangan, kelas="ilus"):
    uri = gambar_uri(nama)
    isi = f'<img src="{uri}" alt="">' if uri else cadangan
    return f'<div class="{kelas}">{isi}</div>'


def angka(x, desimal=4):
    return f"{x:.{desimal}f}".replace(".", ",")


def kategori_bmi(bmi):
    if bmi < 18.5:
        return "berat badan kurang"
    if bmi < 25:
        return "normal"
    if bmi < 30:
        return "berat badan berlebih"
    return "obesitas"


def esc(x):
    return html.escape(str(x))


def svg(isi, ukuran=22):
    """Ikon garis sederhana (gaya Lucide) agar tidak bergantung pada emoji berwarna."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{ukuran}" height="{ukuran}" '
        'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{isi}</svg>'
    )


ISI_STETO = '<path d="M11 2v2"/><path d="M5 2v2"/><path d="M5 3H4a2 2 0 0 0-2 2v4a6 6 0 0 0 12 0V5a2 2 0 0 0-2-2h-1"/><path d="M8 15a6 6 0 0 0 12 0v-3"/><circle cx="20" cy="10" r="2"/>'
IKON_STETO = svg(ISI_STETO, 24)
IKON_BAR = svg('<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>', 16)
IKON_FILE = svg('<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/>', 22)


model, meta = muat_artefak()
POS = meta["kelas_positif"]  # 'yes' = perokok
rentang = meta["rentang_numerik"]
uji = meta.get("metrik_uji", {})
KOLOM = meta["kolom_input"]
CONTOH_CSV = FOLDER / "lima_baris_uji.csv"


# ---------------------------------------------------------- callback status
def ke(halaman):
    st.session_state["halaman"] = halaman


def pilih_mode(m):
    st.session_state["mode"] = m


def tutup_hasil():
    st.session_state.pop("hasil", None)


def pilih_metode(m):
    st.session_state["batch_metode"] = m


def simpan_unggahan():
    f = st.session_state.get(f"berkas_{st.session_state.get('reset_n', 0)}")
    if f is None:
        return
    try:
        st.session_state["data_unggah"] = {"nama": f.name, "df": pd.read_csv(f), "contoh": False}
        st.session_state.pop("galat_unggah", None)
    except Exception as e:  # berkas bukan CSV yang valid
        st.session_state["galat_unggah"] = str(e)


def pakai_contoh():
    st.session_state["data_unggah"] = {
        "nama": CONTOH_CSV.name, "df": pd.read_csv(CONTOH_CSV), "contoh": True,
    }
    st.session_state.pop("galat_unggah", None)


def hapus_file():
    st.session_state.pop("data_unggah", None)
    st.session_state["reset_n"] = st.session_state.get("reset_n", 0) + 1


def sinkron_teks():
    st.session_state["teks_manual"] = st.session_state["teks_manual_w"]


def isi_contoh_manual():
    teks = "\n".join(
        ",".join(str(CONTOH_MANUAL[k][i]) for k in KOLOM) for i in range(3)
    )
    st.session_state["teks_manual"] = teks
    st.session_state["teks_manual_w"] = teks


def ulang_batch():
    for k in ("batch", "data_unggah", "galat_unggah"):
        st.session_state.pop(k, None)
    st.session_state["lihat_hasil"] = False
    st.session_state["teks_manual"] = ""
    st.session_state["teks_manual_w"] = ""
    st.session_state["reset_n"] = st.session_state.get("reset_n", 0) + 1


def kembali_ke_input():
    st.session_state["lihat_hasil"] = False


# --------------------------------------------------------------- navigasi
NAV = [
    ("prediksi", "Prediksi", ":material/stethoscope:"),
    ("model", "Tentang Model", ":material/bar_chart:"),
    ("batch", "Uji Banyak Baris", ":material/folder_open:"),
]


def render_nav():
    """Rel navigasi kiri (desktop/tablet) yang berubah jadi tab bawah di ponsel.

    Dipanggil paling akhir karena posisinya fixed lewat CSS, jadi tidak
    menambah jarak di bagian atas halaman.
    """
    with st.container(key="rail"):
        with st.container(key="rail_logo"):
            st.markdown(
                ilustrasi("logo_stetoskop", svg(ISI_STETO, 34), "logo"),
                unsafe_allow_html=True,
            )
        with st.container(key="rail_nav"):
            for kunci, label, ikon in NAV:
                st.button(
                    label, key=f"nav_{kunci}", icon=ikon, on_click=ke, args=(kunci,),
                    type="primary" if HALAMAN == kunci else "secondary",
                )
        with st.container(key="rail_bawah"):
            st.markdown(
                ilustrasi("ikon_paru", "🫁", "paru") + '<div class="inf">INF 5B</div>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------- bilah aplikasi
with st.container(horizontal=True, vertical_alignment="center", key="appbar"):
    st.markdown(
        f'<div class="judul-bar"><span class="ikon">{IKON_STETO}</span>'
        '<span class="t">Prediksi Status Perokok</span>'
        '<span class="k">Proyek Akhir Pembelajaran Mesin · INF62325</span></div>',
        unsafe_allow_html=True,
    )
    with st.container(horizontal=True, vertical_alignment="center",
                      horizontal_alignment="right", key="modewrap"):
        st.markdown('<span class="mode-label">Mode</span>', unsafe_allow_html=True)
        with st.container(horizontal=True, key="modebox"):
            for m, ikon, ket in (("full", ":material/palette:", "Full Color"),
                                 ("clean", ":material/water_drop:", "Clean")):
                with st.container(key="mode_on" if MODE == m else f"mode_{m}"):
                    st.button(ikon, key=f"btn_mode_{m}", on_click=pilih_mode,
                              args=(m,), help=ket)


# ------------------------------------------------------------- halaman
def halaman_prediksi():
    judul, metrik = st.columns([1, 1.04], gap="large", vertical_alignment="center")
    with judul:
        st.markdown(
            '<div class="h-halaman">Prediksi Status Perokok</div>'
            '<p class="sub-halaman">Model machine learning untuk memperkirakan status '
            "merokok berdasarkan data kesehatan peserta asuransi.</p>",
            unsafe_allow_html=True,
        )
    with metrik:
        with st.container(key="metrik_row"):
            c1, c2, c3, c4 = st.columns(4, gap="small")
            c1.markdown(f'<div class="metrik m1"><span class="nama">Macro-F1</span><span class="nilai">{angka(uji.get("macro_f1", 0), 2)}</span></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="metrik m2"><span class="nama">F1 Perokok</span><span class="nilai">{angka(uji.get("f1_perokok", 0), 2)}</span></div>', unsafe_allow_html=True)
            c3.markdown(f'<div class="metrik m3"><span class="nama">Akurasi</span><span class="nilai">{angka(uji.get("accuracy", 0), 2)}</span></div>', unsafe_allow_html=True)
            with c4:
                st.button("Lihat data →", key="btn_data_uji", on_click=ke, args=("batch",),
                          help="Buka Uji Banyak Baris (data uji 268 baris, 55 perokok)")

    terakhir = st.session_state.get(
        "isian_terakhir",
        {"age": 35, "sex": "male", "bmi": 30.0, "children": 0, "region": "northeast"},
    )
    kiri, kanan = st.columns([10, 10.4], gap="large")

    with kiri:
        with st.form("form_prediksi", border=False):
            st.markdown('<div class="h-kartu">Input Data</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                umur = st.number_input(
                    "Umur (tahun)",
                    min_value=int(rentang["age"][0]), max_value=int(rentang["age"][1]),
                    value=int(terakhir["age"]), step=1,
                )
                st.caption("Masukkan usia (contoh: 35)")
            with c2:
                bmi = st.number_input(
                    "BMI (kg/m²)",
                    min_value=math.floor(rentang["bmi"][0] * 10) / 10,
                    max_value=math.ceil(rentang["bmi"][1] * 10) / 10,
                    value=float(terakhir["bmi"]), step=0.1, format="%.1f",
                )
                st.caption("Masukkan nilai BMI (kg/m²)")
            anak = st.number_input(
                "Jumlah anak / tanggungan",
                min_value=int(rentang["children"][0]), max_value=int(rentang["children"][1]),
                value=int(terakhir["children"]), step=1,
            )
            st.caption("Masukkan jumlah anak/tanggungan (contoh: 1)")

            opsi_sex = sorted(meta["nilai_kategorik"]["sex"], key=lambda x: x != "male")
            s1, s2 = st.columns([3, 1.3])
            with s1:
                sex = st.radio(
                    "Jenis kelamin", opsi_sex,
                    index=opsi_sex.index(terakhir["sex"]) if terakhir["sex"] in opsi_sex else 0,
                    format_func=lambda x: LABEL_SEX_SEG.get(x, x),
                    horizontal=True, label_visibility="collapsed",
                )
            with s2:
                st.markdown('<div class="label-kanan">Jenis kelamin</div>', unsafe_allow_html=True)
            opsi_region = meta["nilai_kategorik"]["region"]
            region = st.selectbox(
                "Wilayah tempat tinggal (AS)", opsi_region,
                index=opsi_region.index(terakhir["region"]) if terakhir["region"] in opsi_region else 0,
                format_func=lambda x: LABEL_REGION.get(x, x),
            )
            kirim = st.form_submit_button(
                "↻  Uji ulang" if st.session_state.get("hasil") else "✦  Prediksi status merokok  →",
                type="primary",
            )

        if kirim:
            isian = {"age": umur, "sex": sex, "bmi": bmi, "children": anak, "region": region}
            st.session_state["isian_terakhir"] = isian
            # Urutan kolom disamakan dengan urutan saat model dilatih.
            baris = pd.DataFrame([isian])[meta["kolom_input"]]
            st.session_state["hasil"] = {
                "isian": isian,
                "kelas": str(model.predict(baris)[0]),
                "peluang": (
                    [float(p) for p in model.predict_proba(baris)[0]]
                    if hasattr(model, "predict_proba") else None
                ),
                "kelas_model": [str(k) for k in model.classes_],
            }
            st.rerun()

    with kanan:
        with st.container(key="kartu_hasil"):
            hasil = st.session_state.get("hasil")
            h1, h2 = st.columns([9, 1], vertical_alignment="center")
            with h1:
                st.markdown(
                    f'<div class="judul-hasil"><span class="kotak">{IKON_BAR}</span>Prediction Result</div>',
                    unsafe_allow_html=True,
                )
            if hasil is not None:
                with h2:
                    st.button("✕", key="tutup_hasil", on_click=tutup_hasil, help="Hapus hasil")

            ilus_rokok = ilustrasi("ilustrasi_rokok", "🚬")
            if hasil is None:
                st.markdown(
                    f'<div class="hasil-baris">{ilus_rokok}<div>'
                    '<div class="hasil-judul">Belum ada hasil prediksi</div>'
                    '<p class="hasil-teks">Klik “Prediksi status merokok” untuk melihat '
                    "hasil dari data peserta di sebelah kiri.</p></div></div>",
                    unsafe_allow_html=True,
                )
            else:
                perokok = hasil["kelas"] == POS
                gaya = "ya" if perokok else "tidak"
                peluang = hasil["peluang"]
                blok_skor = ""
                catatan_k1 = ""
                if peluang is not None:
                    if all(p in (0.0, 1.0) for p in peluang):
                        blok_skor = (
                            '<div class="k1-note">Model ini memakai k=1, sehingga hanya '
                            "menghasilkan 0 atau 1. Itu bukan tingkat keyakinan.</div>"
                        )
                    else:
                        p_pred = peluang[hasil["kelas_model"].index(hasil["kelas"])]
                        rincian = " · ".join(
                            f"{'Perokok' if k == POS else 'Bukan perokok'}: {p:.0%}"
                            for k, p in zip(hasil["kelas_model"], peluang)
                        )
                        blok_skor = (
                            '<div class="hasil-kecil">Confidence Score</div>'
                            f'<div class="skor">{p_pred:.1%}</div>'
                            f'<div class="bar {gaya}"><span style="width:{p_pred:.1%}"></span></div>'
                            f'<div class="ringkas">{esc(rincian)}</div>'
                        )
                st.markdown(
                    f'<div class="hasil-baris">{ilus_rokok}<div>'
                    '<div class="hasil-kecil">You are likely to be a</div>'
                    f'<div class="pill {gaya}">{"Smoker" if perokok else "Non-Smoker"}</div>'
                    f"{blok_skor}</div></div>{catatan_k1}",
                    unsafe_allow_html=True,
                )
                i = hasil["isian"]
                st.markdown(
                    '<div class="ringkas" style="margin:2px 0 0">'
                    f"<b>{i['age']} tahun</b> · <b>{LABEL_SEX.get(i['sex'], i['sex'])}</b> · "
                    f"BMI <b>{i['bmi']:.1f}</b> ({kategori_bmi(i['bmi'])}) · "
                    f"<b>{i['children']}</b> anak · <b>{LABEL_REGION.get(i['region'], i['region'])}</b></div>",
                    unsafe_allow_html=True,
                )

            st.markdown(
                '<div class="catatan"><span class="i">ⓘ</span><span>This prediction is based on '
                "a machine learning model and may not be 100% accurate. Ini dugaan statistik, "
                "bukan kepastian. Kelima fitur lemah untuk membedakan perokok, jadi jangan "
                "dipakai untuk menentukan premi atau menilai individu.</span></div>",
                unsafe_allow_html=True,
            )

        with st.container(key="kartu_mini"):
            ma, mb = st.columns([5, 1.5], vertical_alignment="center")
            with ma:
                st.markdown(
                    f'<div class="kartu-mini-isi">{ilustrasi("ilustrasi_lampu", "💡")}'
                    '<div><div class="judul">Tentang model</div>'
                    '<div class="isi">This web app uses Machine Learning to predict whether a '
                    "person is a smoker based on health data.</div></div></div>",
                    unsafe_allow_html=True,
                )
            with mb:
                st.button("Learn More  →", key="btn_learn", on_click=ke, args=("model",))


def halaman_model():
    st.markdown(
        '<div class="eyebrow">Pembelajaran Mesin · INF62325</div>'
        '<div class="h-halaman">Tentang Model</div>'
        '<p class="sub-halaman" style="max-width:none">Kenali data masukan dan cara membaca '
        "hasil prediksi status merokok. Angka dihitung pada data uji (268 baris, 55 perokok) "
        "dan dibandingkan dengan tolok ukur, yaitu model yang selalu menjawab "
        "“bukan perokok”.</p>",
        unsafe_allow_html=True,
    )
    m1, m2, m3 = st.columns(3)
    if "macro_f1" in uji:
        m1.markdown(
            f'<div class="metrik t m1"><span class="nama">Macro-F1</span>'
            f'<span class="nilai">{angka(uji["macro_f1"])}</span>'
            f'<span class="delta">+{angka(uji["macro_f1"] - TOLOK_MACRO_F1)} dari tolok ukur</span></div>',
            unsafe_allow_html=True)
    if "f1_perokok" in uji:
        m2.markdown(
            f'<div class="metrik t m2"><span class="nama">F1 kelas perokok</span>'
            f'<span class="nilai">{angka(uji["f1_perokok"])}</span>'
            '<span class="delta">tolok ukur: 0,0000</span></div>',
            unsafe_allow_html=True)
    if "accuracy" in uji:
        m3.markdown(
            f'<div class="metrik t m3"><span class="nama">Akurasi</span>'
            f'<span class="nilai">{angka(uji["accuracy"])}</span>'
            f'<span class="delta">-{angka(TOLOK_AKURASI - uji["accuracy"])} dari tolok ukur</span></div>',
            unsafe_allow_html=True)

    k1, k2 = st.columns(2, gap="medium")
    with k1:
        with st.container(key="kartu_a"):
            st.markdown(
                '<div class="eyebrow">01 · Data peserta</div>'
                '<div class="h-kartu">Apa yang dibaca model?</div>'
                '<p class="teks">Model menggunakan umur, BMI, jumlah anak atau tanggungan, '
                "jenis kelamin, dan wilayah tempat tinggal di AS untuk memperkirakan status "
                "merokok.</p>",
                unsafe_allow_html=True,
            )
            st.button("Coba Uji Banyak Baris  →", key="btn_coba", on_click=ke, args=("batch",))
    with k2:
        with st.container(key="kartu_b"):
            st.markdown(
                '<div class="eyebrow">02 · Interpretasi</div>'
                '<div class="h-kartu">Apa arti hasilnya?</div>'
                '<p class="teks">Hasil menunjukkan kelas prediksi (dan skor keyakinan bila '
                "model menghasilkannya). Prediksi bisa keliru dan tidak boleh dipakai sebagai "
                "diagnosis atau pengganti penilaian klinis.</p>",
                unsafe_allow_html=True,
            )
            st.button("←  Kembali ke Prediksi", key="btn_kembali", on_click=ke, args=("prediksi",))

    st.markdown('<div class="h-kartu" style="margin-top:1.2rem">Cara membaca angka ini</div>',
                unsafe_allow_html=True)
    st.markdown(
        "- **Macro-F1** sedikit di atas tolok ukur, tetapi selisihnya kecil.\n"
        "- **Akurasi justru di bawah tolok ukur.** Kelas perokok hanya 20% data, "
        "jadi menjawab \"bukan perokok\" terus-menerus sudah akurat sekitar 79%.\n"
        "- **Sinyal pada fitur lemah.** Umur, BMI, jumlah anak, jenis kelamin, dan "
        "wilayah hampir tidak berkorelasi dengan status merokok."
    )
    with st.expander("Tentang data dan keterbatasan"):
        st.write(
            "Model dilatih pada Medical Cost Personal Datasets (Choi, Kaggle), "
            "data simulasi yang tidak mewakili peserta asuransi nyata. Kolom "
            "`charges` sengaja tidak dipakai karena baru diketahui setelah klaim "
            "terjadi dan menyebabkan kebocoran data."
        )
        if "catatan_peluang" in meta:
            st.write(meta["catatan_peluang"])
        st.warning(
            "Hasil tidak boleh dipakai untuk keputusan nyata, misalnya penentuan "
            "premi atau penilaian individu."
        )


def tabel_hasil_html(data, batas=200):
    """Tabel hasil bergaya Figma; nilai di-escape agar aman dari HTML di CSV."""
    nama_kolom = {"age": "Umur", "bmi": "BMI", "children": "Tanggungan",
                  "sex": "Jenis kelamin", "region": "Wilayah (AS)"}
    urut = [k for k in ["age", "bmi", "children", "sex", "region"] if k in data.columns]
    urut += [k for k in data.columns if k not in urut and k != "y_prediksi_aplikasi"]
    kepala = "<th>No.</th>" + "".join(f"<th>{esc(nama_kolom.get(k, k))}</th>" for k in urut)
    kepala += "<th>Prediksi</th>"
    baris_html = []
    for n, (_, r) in enumerate(data.head(batas).iterrows(), start=1):
        sel = f"<td>{n:02d}</td>"
        for k in urut:
            v = r[k]
            if k in ("sex", "region") and isinstance(v, str):
                v = v.capitalize()
            sel += f"<td>{esc(v)}</td>"
        ya = str(r["y_prediksi_aplikasi"]) == POS
        sel += f'<td class="{"ya" if ya else "tidak"}">{"Smoker" if ya else "Non-Smoker"}</td>'
        baris_html.append(f"<tr>{sel}</tr>")
    return (
        '<div class="tabel-bungkus"><table class="hasil"><thead><tr>'
        f'{kepala}</tr></thead><tbody>{"".join(baris_html)}</tbody></table></div>'
    )


def halaman_batch():
    batch = st.session_state.get("batch")
    if batch is not None and st.session_state.get("lihat_hasil"):
        tampil_hasil_batch(batch)
        return

    st.markdown(
        '<div class="eyebrow">Prediksi kelompok data</div>'
        '<div class="h-halaman">Uji Banyak Baris</div>'
        '<p class="sub-halaman" style="max-width:none">Unggah file CSV atau ketik data '
        "peserta untuk menguji beberapa baris sekaligus. Jika ada kolom "
        "<code>y_prediksi_colab</code>, aplikasi akan memeriksa apakah prediksinya sama "
        "dengan prediksi di Colab.</p>",
        unsafe_allow_html=True,
    )
    metode = st.session_state.get("batch_metode", "unggah")
    kolom_kiri, kolom_kanan = st.columns([2.13, 1], gap="medium")

    with kolom_kiri:
        with st.container(key="kartu_metode"):
            with st.container(horizontal=True, key="seg_metode"):
                st.button("⇪  Unggah File", key="m_unggah", on_click=pilih_metode, args=("unggah",),
                          type="primary" if metode == "unggah" else "secondary")
                st.button("⌨  Ketik Manual", key="m_manual", on_click=pilih_metode, args=("manual",),
                          type="primary" if metode == "manual" else "secondary")

            data_masuk, sumber, kurang = None, "", []
            dm = st.session_state.get("data_unggah")
            if metode == "unggah":
                st.markdown('<div class="h-kartu" style="margin-top:.6rem">Unggah data peserta</div>'
                            '<p class="teks">Masukkan data peserta dalam format CSV.</p>',
                            unsafe_allow_html=True)
                if dm is None:
                    st.file_uploader(
                        "Berkas CSV", type="csv", label_visibility="collapsed",
                        key=f"berkas_{st.session_state.get('reset_n', 0)}",
                        on_change=simpan_unggahan,
                    )
                    if st.session_state.get("galat_unggah"):
                        st.error(f"Berkas tidak bisa dibaca: {st.session_state['galat_unggah']}")
                else:
                    ket = "File contoh siap diuji" if dm["contoh"] else "File siap diuji"
                    with st.container(key="siap_box"):
                        st.markdown(
                            '<div class="siap"><div class="ck">✓</div>'
                            f'<div class="nm">{esc(dm["nama"])}</div>'
                            f'<div class="ds">{len(dm["df"])} baris · {ket}</div></div>',
                            unsafe_allow_html=True,
                        )
                        st.button("Hapus file", key="btn_hapus", on_click=hapus_file)
                    data_masuk = dm["df"]
                    sumber = "File contoh" if dm["contoh"] else "Berkas CSV"
            else:
                st.markdown('<div class="h-kartu" style="margin-top:.6rem">Ketik data peserta</div>'
                            '<p class="teks">Tulis satu peserta per baris. Pisahkan setiap nilai '
                            "dengan koma.</p>"
                            f'<div class="format-kode" style="margin-top:0">{esc(",".join(KOLOM))}</div>',
                            unsafe_allow_html=True)
                teks = st.text_area(
                    "Data manual", value=st.session_state.get("teks_manual", ""),
                    key="teks_manual_w", on_change=sinkron_teks, height=170,
                    label_visibility="collapsed",
                    placeholder="Masukkan satu peserta per baris…  contoh: 35,male,30.0,0,northeast",
                )
                baris_teks = [b.strip() for b in teks.splitlines() if b.strip()]
                if baris_teks and baris_teks[0].replace(" ", "").lower() == ",".join(KOLOM):
                    baris_teks = baris_teks[1:]  # header boleh ikut diketik
                if baris_teks:
                    try:
                        data_masuk = pd.read_csv(
                            StringIO(",".join(KOLOM) + "\n" + "\n".join(baris_teks)),
                            skipinitialspace=True,
                        )
                        sumber = "Ketik manual"
                    except Exception as e:  # format baris salah
                        st.error(f"Data manual tidak bisa dibaca: {e}")

            if data_masuk is not None:
                kurang = [k for k in KOLOM if k not in data_masuk.columns]
                if kurang:
                    st.error(f"Kolom berikut tidak ada di berkas: {kurang}")
            siap = data_masuk is not None and not kurang

            aksi_a, aksi_b, aksi_c = st.columns([1, 1, 1.1], vertical_alignment="center")
            with aksi_a:
                if metode == "manual":
                    st.button("Isi Data Contoh", key="btn_isi", on_click=isi_contoh_manual)
                elif dm is None and CONTOH_CSV.exists():
                    st.button("Gunakan File Contoh", key="btn_contoh", on_click=pakai_contoh)
                elif dm is not None:
                    st.markdown(
                        f'<div class="teks" style="margin:0">{"File contoh dimuat" if dm["contoh"] else "File dimuat"}</div>',
                        unsafe_allow_html=True,
                    )
            with aksi_b:
                if metode == "unggah" and dm is None and CONTOH_CSV.exists():
                    st.download_button(
                        "Unduh contoh berkas", data=CONTOH_CSV.read_bytes(),
                        file_name="lima_baris_uji.csv", mime="text/csv",
                    )
            with aksi_c:
                with st.container(key="run_wrap"):
                    jalankan = st.button("Uji Banyak Baris  →", type="primary",
                                         disabled=not siap, key="jalankan_batch")
            st.markdown(
                '<div class="ringkas">ⓘ  Prototipe ini memakai model pada data simulasi, '
                "bukan prediksi untuk data kesehatan nyata.</div>",
                unsafe_allow_html=True,
            )
            if jalankan and siap:
                try:
                    data = data_masuk.copy()
                    data["y_prediksi_aplikasi"] = model.predict(data[KOLOM])
                    st.session_state["batch"] = {"data": data, "sumber": sumber}
                    st.session_state["lihat_hasil"] = True
                    st.rerun()
                except Exception as e:  # nilai/kategori tidak sesuai dengan model
                    st.session_state.pop("batch", None)
                    st.error(f"Prediksi gagal. Periksa isi dan tipe data tiap kolom. ({e})")

    with kolom_kanan:
        daftar = {
            "age": "Umur dalam tahun",
            "sex": " atau ".join(meta["nilai_kategorik"]["sex"]),
            "bmi": "BMI (kg/m²), gunakan titik desimal",
            "children": "Jumlah anak atau tanggungan",
            "region": "Wilayah tempat tinggal di AS",
        }
        baris_format = "".join(
            f'<div class="format-baris"><code>{esc(k)}</code><span>{esc(daftar.get(k, ""))}</span></div>'
            for k in KOLOM
        )
        with st.container(key="kartu_format"):
            st.markdown(
                f'<div class="lencana">{IKON_FILE}</div><div class="h-kartu">Format Data</div>'
                '<p class="teks">Gunakan urutan kolom ini untuk unggah CSV maupun input manual.</p>'
                f'<div class="format-kode">{esc(",".join(KOLOM))}</div>{baris_format}',
                unsafe_allow_html=True,
            )


def tampil_hasil_batch(batch):
    data = batch["data"]
    n_total = len(data)
    n_perokok = int((data["y_prediksi_aplikasi"].astype(str) == POS).sum())
    st.markdown(
        '<div class="eyebrow">Prediksi kelompok data</div>'
        '<div class="h-halaman">Hasil Uji Banyak Baris</div>'
        '<p class="sub-halaman" style="max-width:none">Tinjau prediksi untuk setiap peserta '
        "dalam kelompok data.</p>",
        unsafe_allow_html=True,
    )
    r1, r2, r3 = st.columns(3)
    r1.markdown(f'<div class="metrik b total"><span class="nama">Baris diuji</span><span class="nilai">{n_total}</span></div>', unsafe_allow_html=True)
    r2.markdown(f'<div class="metrik b ok"><span class="nama">Non-Smoker</span><span class="nilai">{n_total - n_perokok}</span></div>', unsafe_allow_html=True)
    r3.markdown(f'<div class="metrik b yes"><span class="nama">Smoker</span><span class="nilai">{n_perokok}</span></div>', unsafe_allow_html=True)

    with st.container(key="kartu_tabel"):
        st.markdown(
            '<div class="baris-judul"><div class="h-kartu" style="margin:0">Prediksi per peserta</div>'
            f'<span class="chip-tabel">{esc(batch["sumber"])}</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(tabel_hasil_html(data), unsafe_allow_html=True)
        if n_total > 200:
            st.caption(f"Menampilkan 200 dari {n_total} baris. Unduh hasil untuk melihat semuanya.")
        st.markdown(
            '<div class="ringkas">ⓘ  Hasil ini adalah simulasi prototipe, bukan prediksi '
            "untuk data kesehatan nyata.</div>",
            unsafe_allow_html=True,
        )
        if "y_prediksi_colab" in data.columns:
            cocok = (data["y_prediksi_colab"] == data["y_prediksi_aplikasi"]).all()
            if cocok:
                st.success("Seluruh prediksi aplikasi sama dengan prediksi Colab.")
            else:
                st.error(
                    "Ada prediksi yang berbeda. Periksa urutan kolom, tipe data, "
                    "dan apakah berkas model yang diunggah sudah versi terbaru."
                )

    with st.container(horizontal=True, key="aksi_hasil"):
        st.button("←  Kembali ke input", key="btn_kembali_input", on_click=kembali_ke_input)
        st.button("Uji data baru  →", key="btn_data_baru", type="primary", on_click=ulang_batch)
        st.download_button("Unduh hasil (CSV)", data.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_uji_banyak_baris.csv", mime="text/csv")


# --------------------------------------------------------------- tampilkan
if HALAMAN == "model":
    halaman_model()
elif HALAMAN == "batch":
    halaman_batch()
else:
    halaman_prediksi()

st.markdown(
    '<div class="kaki"><span>© 2026 Kelompok 1 INF 5B · UIN Siber Syekh Nurjati Cirebon</span>'
    f'<span>Healthy Choice, Brighter Future  ♡ · {esc(meta["nama_model"])}</span></div>',
    unsafe_allow_html=True,
)

render_nav()