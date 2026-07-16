"""
MangoScan - Sistem Klasifikasi Kematangan Buah Mangga
Dibangun dengan Streamlit + TensorFlow/Keras (MobileNetV2 Transfer Learning)

Struktur folder yang diharapkan (sejajar dengan file ini):
    app.py
    mango_ripeness_mobilenetv2.keras
    labels.json
    feature_centroids.json
    mango_illustration.svg

CATATAN REVISI TAMPILAN:
Seluruh logika inferensi (pemuatan model, threshold, mekanisme penolakan
dua lapis) TIDAK diubah sama sekali dari versi sebelumnya. Perubahan pada
file ini murni pada sisi tampilan (CSS, layout, navigasi, dan penambahan
gambar) agar terasa lebih modern, full-width, dan dengan navigasi tab yang
bisa digeser (scrollable) alih-alih tombol kotak.
"""

import json
import os

import numpy as np
import streamlit as st
from PIL import Image

# TensorFlow di-import belakangan di dalam fungsi cache agar halaman non-klasifikasi
# tetap terasa ringan saat pertama kali dibuka.


# ============================================================================
# KONFIGURASI DASAR & PATH
# ============================================================================

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "mango_ripeness_mobilenetv2.keras")
LABELS_PATH = os.path.join(APP_DIR, "labels.json")
CENTROIDS_PATH = os.path.join(APP_DIR, "feature_centroids.json")
ILLUSTRATION_PATH = os.path.join(APP_DIR, "mango_illustration.svg")

IMG_SIZE = (224, 224)
EMBEDDING_LAYER_NAME = "global_average_pooling"

CONFIDENCE_THRESHOLD = 0.60
MARGIN_THRESHOLD = 0.15
FEATURE_MARGIN_MULTIPLIER = 1.0

MODEL_ACCURACY_TEXT = "90%"
MODEL_ARCHITECTURE_TEXT = "MobileNetV2 (Transfer Learning + Fine-Tuning)"
TOTAL_CATEGORIES = 3

NAV_ITEMS = ["Beranda", "Manfaat Buah Mangga", "Klasifikasi", "Kontak"]

# Gambar pendukung tampilan (dekoratif saja, tidak memengaruhi cara kerja sistem).
HERO_IMAGE_URL = "https://images.unsplash.com/photo-1524807621076-c7ba046f3f3a?auto=format&fit=crop&w=1600&q=80"
TENTANG_IMAGE_URL = "https://images.unsplash.com/photo-1550825570-659f94cc3a9c?auto=format&fit=crop&w=1600&q=80"
MANFAAT_IMAGE_URL = "https://images.unsplash.com/photo-1631178306815-7f9a2cb0aafb?auto=format&fit=crop&w=1600&q=80"
KLASIFIKASI_IMAGE_URL = "https://images.unsplash.com/photo-1644204010805-90a62ab0bdc9?auto=format&fit=crop&w=1200&q=80"

# Informasi tiap kategori kematangan. Kunci HARUS sama persis dengan nama kelas
# pada labels.json (hasil sorted(os.listdir(TRAIN_DIR)) saat training: Ripe, Rotten, Unripe).
CATEGORY_INFO = {
    "Ripe": {
        "label_id": "Matang",
        "tagline": "Siap dikonsumsi langsung",
        "icon": "🥭",
        "ciri": [
            "Kulit didominasi warna kuning hingga jingga kemerahan",
            "Tekstur daging buah mulai melunak saat ditekan lembut",
            "Aroma harum khas mangga cukup tercium dari bagian tangkai",
            "Rasa manis dengan sedikit sensasi asam segar",
        ],
        "saran": "Kondisi terbaik untuk langsung dikonsumsi segar, dijadikan jus, atau puding mangga. Simpan pada suhu ruang dan habiskan dalam 1-2 hari agar kualitasnya optimal.",
        "accent": "var(--mango-yellow)",
    },
    "Unripe": {
        "label_id": "Mentah",
        "tagline": "Belum siap konsumsi langsung",
        "icon": "🍏",
        "ciri": [
            "Kulit masih hijau tua dan terasa keras saat dipegang",
            "Daging buah renyah, padat, dan belum mengeluarkan aroma manis",
            "Rasa didominasi asam dan sedikit sepat",
            "Getah pada tangkai masih cukup pekat saat dipotong",
        ],
        "saran": "Cocok diolah menjadi rujak, asinan, atau acar mangga muda. Jika ingin dikonsumsi matang, simpan di suhu ruang selama beberapa hari hingga warnanya berubah.",
        "accent": "var(--leaf-green)",
    },
    "Rotten": {
        "label_id": "Busuk",
        "tagline": "Tidak layak dikonsumsi",
        "icon": "🟤",
        "ciri": [
            "Muncul bercak cokelat kehitaman atau area lembek pada kulit",
            "Tekstur daging buah terlalu lunak, berair, atau berjamur",
            "Aroma cenderung asam menyengat atau tidak segar",
            "Kulit mulai keriput dan kehilangan kekencangan",
        ],
        "saran": "Sebaiknya tidak dikonsumsi. Buah pada tahap ini sudah melewati masa simpan optimal dan berisiko menimbulkan gangguan pencernaan bila tetap dimakan.",
        "accent": "var(--muted-brown)",
    },
}


# ============================================================================
# IKON (SVG garis minimalis) — pengganti emoji dekoratif
# Emoji HANYA dipertahankan pada 3 kategori kematangan di CATEGORY_INFO di atas
# (mangga, apel hijau, coklat), sesuai permintaan. Seluruh ikon dekoratif lain
# (logo, fitur, manfaat, teknologi) memakai SVG garis sederhana agar tampilan
# lebih rapi, konsisten, dan tidak terlihat seperti emoji.
# ============================================================================

ICON_PATHS = {
    "mango": '<path d="M12 3c-4.5 0-8 4-8 9.2 0 5.3 4.3 9.3 8 9.3s8-4 8-9.3C20 7 16.5 3 12 3z"/>',
    "bolt": '<path d="M13 2 4 14h6l-1 8 9-12h-6l1-8z"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.4" fill="currentColor" stroke="none"/>',
    "shield-x": '<path d="M12 3 5 6v6c0 5 3 8.5 7 9.9 4-1.4 7-4.9 7-9.9V6z"/><line x1="9.5" y1="9.5" x2="14.5" y2="14.5"/><line x1="14.5" y1="9.5" x2="9.5" y2="14.5"/>',
    "shield-check": '<path d="M12 3 5 6v6c0 5 3 8.5 7 9.9 4-1.4 7-4.9 7-9.9V6z"/><path d="M9 12.2l2 2 4-4.4"/>',
    "droplet": '<path d="M12 3c4 5 6.5 8.6 6.5 12A6.5 6.5 0 0 1 5.5 15C5.5 11.6 8 8 12 3z"/>',
    "eye": '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7-10-7-10-7z"/><circle cx="12" cy="12" r="3"/>',
    "leaf": '<path d="M4 20c0-9.5 7-16 16-16 0 9.5-7 16-16 16z"/><path d="M4 20 13.5 10.5"/>',
    "wind": '<path d="M4 8h11a3 3 0 1 0-3-3"/><path d="M4 16h13a3 3 0 1 1-3 3"/><path d="M4 12h16"/>',
    "code": '<polyline points="9 7 4 12 9 17"/><polyline points="15 7 20 12 15 17"/>',
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><circle cx="9.5" cy="9.5" r="0.6" fill="currentColor" stroke="none"/><circle cx="14.5" cy="9.5" r="0.6" fill="currentColor" stroke="none"/><circle cx="9.5" cy="14.5" r="0.6" fill="currentColor" stroke="none"/><circle cx="14.5" cy="14.5" r="0.6" fill="currentColor" stroke="none"/>',
    "window": '<rect x="3" y="4" width="18" height="16" rx="2"/><line x1="3" y1="9" x2="21" y2="9"/>',
    "smartphone": '<rect x="7" y="2" width="10" height="20" rx="2"/><line x1="11" y1="18" x2="13" y2="18"/>',
}


def svg_icon(name, size=20, color="currentColor", stroke_width=1.8):
    """Menghasilkan markup SVG inline sebagai pengganti emoji dekoratif."""
    inner = ICON_PATHS.get(name, "")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" '
        f'stroke-linecap="round" stroke-linejoin="round">{inner}</svg>'
    )


def render_hero(eyebrow, title, desc, image_url=None, min_height=300, extra_html=""):
    """Header foto full-bleed yang konsisten dipakai di SEMUA halaman (gaya Beranda)."""
    if image_url:
        bg = (
            "linear-gradient(180deg, rgba(20,26,15,0.15) 0%, rgba(18,26,14,0.86) 100%), "
            f"url('{image_url}')"
        )
    else:
        bg = "linear-gradient(135deg, var(--leaf-green) 0%, var(--leaf-green-deep) 100%)"

    # PENTING: dirakit sebagai SATU baris tanpa baris kosong/menjorok di
    # tengah. Jika ada baris berisi hanya spasi (mis. saat extra_html=""),
    # Markdown akan menganggap blok HTML "selesai" di baris kosong itu,
    # lalu sisa tag (</div></div>) dibaca sebagai teks/kode biasa — itulah
    # penyebab tag mentah sempat muncul di layar.
    html = (
        f'<div class="hero-banner" style="min-height:{min_height}px; background-image: {bg};">'
        '<div class="hero-banner-content">'
        f'<span class="hero-eyebrow">{eyebrow}</span>'
        f'<h1>{title}</h1>'
        f'<p>{desc}</p>'
        f'{extra_html}'
        '</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


# ============================================================================
# GAYA / TEMA (MODERN, FULL-WIDTH, TAB SCROLLABLE)
# ============================================================================

def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500&display=swap');

        :root {
            --cream: #F7F4EC;
            --sage-tint: #EDF2E4;
            --card: #FFFFFF;
            --leaf-green: #7FA271;
            --leaf-green-deep: #3F5A38;
            --mango-yellow: #EFC373;
            --mango-blush: #E2A180;
            --muted-brown: #B08D74;
            --text-main: #2A2820;
            --text-muted: #726F60;
            --border-soft: #E7E2D0;
            --shadow-soft: 0 10px 30px rgba(63, 90, 56, 0.08);
            --shadow-lift: 0 18px 40px rgba(63, 90, 56, 0.14);
            --radius-lg: 22px;
            --radius-md: 16px;
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
            color: var(--text-main);
        }

        .stApp {
            background: linear-gradient(180deg, var(--cream) 0%, var(--cream) 45%, var(--sage-tint) 100%);
        }

        h1, h2, h3, h4, .display-font {
            font-family: 'Outfit', sans-serif;
            color: var(--leaf-green-deep);
            letter-spacing: -0.01em;
            font-weight: 700;
        }

        .stat-number, .mono-figure {
            font-family: 'IBM Plex Mono', monospace;
        }

        #MainMenu, header, footer {visibility: hidden;}

        /* ---------- Layout full-width (bukan sempit di tengah) ---------- */
        .block-container {
            padding-top: 1.1rem;
            padding-bottom: 3rem;
            padding-left: 4.2vw;
            padding-right: 4.2vw;
            max-width: 100% !important;
        }
        @media (min-width: 1700px) {
            .block-container { padding-left: 6vw; padding-right: 6vw; }
        }
        @media (max-width: 640px) {
            .block-container { padding-left: 1.1rem; padding-right: 1.1rem; }
        }

        /* ---------- Brand row ---------- */
        .brand-row {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.5rem 0 0.9rem 0;
            margin-bottom: 0.2rem;
        }
        .brand-mark {
            width: 40px;
            height: 40px;
            border-radius: 12px;
            background: linear-gradient(135deg, var(--leaf-green) 0%, var(--leaf-green-deep) 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: var(--shadow-soft);
            flex-shrink: 0;
        }
        .brand-mark svg { color: #FFFFFF; }
        .brand-title {
            font-family: 'Outfit', sans-serif;
            font-size: 1.5rem;
            font-weight: 800;
            color: var(--leaf-green-deep);
            line-height: 1.15;
        }
        .brand-subtitle {
            font-size: 0.76rem;
            color: var(--text-muted);
            letter-spacing: 0.5px;
            text-transform: uppercase;
            font-weight: 500;
        }

        /* ---------- Navigasi tab (selalu sejajar horizontal via st.columns,
           BUKAN tombol kotak — gaya underline yang "bergeser" ke tab aktif) ---------- */
        .st-key-navbar {
            border-bottom: 1px solid var(--border-soft);
            margin-bottom: 1.8rem;
        }
        .st-key-navbar [data-testid="stHorizontalBlock"] {
            align-items: center;
            gap: 0 !important;
        }
        .st-key-navbar [data-testid="column"],
        .st-key-navbar [data-testid="stColumn"] {
            width: fit-content !important;
            flex: 0 0 auto !important;
            min-width: 0 !important;
        }
        .st-key-navbar .stButton { margin: 0; }
        .st-key-navbar .stButton > button {
            background: transparent;
            border: none;
            border-bottom: 2.5px solid transparent;
            border-radius: 0;
            padding: 0.65rem 1.05rem;
            font-weight: 500;
            font-size: 0.95rem;
            color: var(--text-muted);
            white-space: nowrap;
            transition: all 0.15s ease;
            box-shadow: none;
        }
        .st-key-navbar .stButton > button:hover {
            color: var(--leaf-green-deep);
            background: rgba(127, 162, 113, 0.08);
        }
        .st-key-navbar .stButton > button:focus:not(:active) {
            box-shadow: none;
            color: var(--leaf-green-deep);
        }
        .st-key-navbar .stButton > button[kind="primary"] {
            background: transparent;
            color: var(--leaf-green-deep);
            border-bottom: 2.5px solid var(--leaf-green-deep);
            font-weight: 700;
        }
        .st-key-navbar .stButton > button[kind="primary"]:hover {
            background: rgba(127, 162, 113, 0.1);
        }
        @media (max-width: 640px) {
            .st-key-navbar [data-testid="stHorizontalBlock"] {
                overflow-x: auto;
                flex-wrap: nowrap !important;
                scrollbar-width: none;
            }
            .st-key-navbar [data-testid="stHorizontalBlock"]::-webkit-scrollbar { display: none; }
        }

        /* ---------- Tombol umum (CTA, upload, dsb) — pill modern ---------- */
        .stButton > button {
            border-radius: 999px;
            border: 1.5px solid var(--border-soft);
            background-color: var(--card);
            color: var(--text-main);
            font-weight: 600;
            font-size: 0.92rem;
            padding: 0.55rem 1.3rem;
            transition: all 0.15s ease;
        }
        .stButton > button:hover {
            border-color: var(--leaf-green);
            color: var(--leaf-green-deep);
            transform: translateY(-1px);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, var(--leaf-green) 0%, var(--leaf-green-deep) 100%);
            border-color: transparent;
            color: #FFFFFF;
            box-shadow: 0 8px 20px rgba(63, 90, 56, 0.22);
        }
        .stButton > button[kind="primary"]:hover {
            box-shadow: 0 10px 26px rgba(63, 90, 56, 0.3);
            transform: translateY(-2px);
        }

        /* ---------- Hero banner (foto full-bleed) ---------- */
        .hero-banner {
            position: relative;
            border-radius: var(--radius-lg);
            overflow: hidden;
            min-height: 380px;
            background-size: cover;
            background-position: center;
            display: flex;
            align-items: flex-end;
            box-shadow: var(--shadow-lift);
            margin-bottom: 1.6rem;
        }
        .hero-banner-content {
            position: relative;
            z-index: 2;
            padding: 2.4rem 2.6rem 2.2rem 2.6rem;
            max-width: 760px;
        }
        .hero-eyebrow {
            display: inline-block;
            font-size: 0.75rem;
            letter-spacing: 1.3px;
            text-transform: uppercase;
            color: #EAF3E1;
            font-weight: 700;
            background: rgba(63, 90, 56, 0.45);
            border: 1px solid rgba(255,255,255,0.35);
            padding: 0.3rem 0.8rem;
            border-radius: 999px;
            margin-bottom: 0.9rem;
            backdrop-filter: blur(2px);
        }
        .hero-banner h1 {
            color: #FFFFFF;
            font-size: 2.5rem;
            line-height: 1.12;
            margin: 0 0 0.7rem 0;
            font-weight: 800;
            text-shadow: 0 2px 18px rgba(0,0,0,0.25);
        }
        .hero-banner p {
            color: #F1F0E8;
            font-size: 1.02rem;
            line-height: 1.65;
            margin: 0;
            text-shadow: 0 1px 10px rgba(0,0,0,0.2);
        }
        @media (max-width: 640px) {
            .hero-banner { min-height: 320px; }
            .hero-banner h1 { font-size: 1.7rem; }
            .hero-banner-content { padding: 1.6rem 1.4rem; }
        }

        /* ---------- Kartu ---------- */
        .soft-card {
            background: var(--card);
            border: 1px solid var(--border-soft);
            border-radius: var(--radius-md);
            padding: 1.5rem 1.7rem;
            box-shadow: var(--shadow-soft);
            margin-bottom: 1rem;
            transition: box-shadow 0.2s ease, transform 0.2s ease;
        }
        .soft-card:hover {
            box-shadow: var(--shadow-lift);
            transform: translateY(-2px);
        }
        .soft-card-tinted {
            background: var(--sage-tint);
            border: 1px solid var(--border-soft);
            border-radius: var(--radius-md);
            padding: 1.4rem 1.6rem;
            margin-bottom: 1rem;
        }

        .eyebrow {
            font-size: 0.76rem;
            letter-spacing: 1.4px;
            text-transform: uppercase;
            color: var(--leaf-green);
            font-weight: 700;
            margin-bottom: 0.35rem;
        }

        .image-banner {
            width: 100%;
            height: 260px;
            object-fit: cover;
            border-radius: var(--radius-lg);
            box-shadow: var(--shadow-soft);
            margin-bottom: 1.4rem;
            display: block;
        }

        .stat-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.9rem;
            margin: 0 0 1.6rem 0;
        }
        .stat-box {
            background: var(--card);
            border: 1px solid var(--border-soft);
            border-radius: var(--radius-md);
            padding: 1.15rem 1.1rem;
            text-align: left;
            transition: transform 0.2s ease;
        }
        .stat-box:hover { transform: translateY(-2px); }
        .stat-number {
            font-size: 1.75rem;
            font-weight: 600;
            color: var(--leaf-green-deep);
            display: block;
        }
        .stat-label {
            font-size: 0.8rem;
            color: var(--text-muted);
            margin-top: 0.15rem;
        }

        .divider-soft {
            border: none;
            border-top: 1px solid var(--border-soft);
            margin: 1.8rem 0;
        }

        .category-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.25rem 0.8rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            color: #FFFFFF;
            margin-bottom: 0.6rem;
        }

        /* ---------- Kartu manfaat (grid modern, bukan list border kiri) ---------- */
        .benefit-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
            gap: 1rem;
            margin: 1.2rem 0 0.4rem 0;
        }
        .benefit-card {
            background: var(--card);
            border: 1px solid var(--border-soft);
            border-radius: var(--radius-md);
            padding: 1.3rem 1.4rem;
            box-shadow: var(--shadow-soft);
            transition: box-shadow 0.2s ease, transform 0.2s ease;
        }
        .benefit-card:hover {
            box-shadow: var(--shadow-lift);
            transform: translateY(-3px);
        }
        .benefit-icon {
            width: 42px;
            height: 42px;
            border-radius: 12px;
            background: var(--sage-tint);
            display: flex;
            align-items: center;
            justify-content: center;
            color: var(--leaf-green-deep);
            margin-bottom: 0.7rem;
        }
        .benefit-card h4 {
            margin: 0 0 0.3rem 0;
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
            color: var(--leaf-green-deep);
            font-size: 1.02rem;
        }
        .benefit-card p {
            margin: 0;
            color: var(--text-muted);
            font-size: 0.9rem;
            line-height: 1.6;
        }

        /* ---------- Fitur (Beranda) ---------- */
        .feature-row {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1rem;
            margin: 1.6rem 0;
        }
        @media (max-width: 900px) {
            .feature-row { grid-template-columns: 1fr; }
            .stat-grid { grid-template-columns: 1fr; }
        }
        .feature-card {
            background: var(--card);
            border: 1px solid var(--border-soft);
            border-radius: var(--radius-md);
            padding: 1.3rem 1.4rem;
        }
        .feature-card .icon-badge {
            width: 44px; height: 44px;
            border-radius: 12px;
            background: linear-gradient(135deg, var(--leaf-green) 0%, var(--leaf-green-deep) 100%);
            display: flex; align-items: center; justify-content: center;
            color: #FFFFFF; margin-bottom: 0.75rem;
        }

        .result-confident {
            background: #F3F8EE;
            border: 1px solid var(--leaf-green);
            border-radius: var(--radius-lg);
            padding: 1.5rem 1.7rem;
            box-shadow: var(--shadow-soft);
        }
        .result-uncertain {
            background: #FBF3EC;
            border: 1px solid var(--mango-blush);
            border-radius: var(--radius-lg);
            padding: 1.5rem 1.7rem;
            box-shadow: var(--shadow-soft);
        }

        .footer-note {
            text-align: center;
            color: var(--text-muted);
            font-size: 0.8rem;
            margin-top: 2.6rem;
            padding-top: 1.3rem;
            border-top: 1px solid var(--border-soft);
        }

        [data-testid="stFileUploaderDropzone"] {
            background: var(--card);
            border: 1.5px dashed var(--border-soft);
            border-radius: var(--radius-md);
        }

        [data-testid="stExpander"] {
            border-radius: var(--radius-md);
            border: 1px solid var(--border-soft);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# PEMUATAN MODEL & ARTEFAK (DI-CACHE) — TIDAK DIUBAH
# ============================================================================

@st.cache_resource(show_spinner="Memuat model klasifikasi...")
def load_artifacts():
    from tensorflow import keras

    model = keras.models.load_model(MODEL_PATH)

    with open(LABELS_PATH, "r") as f:
        label_map = json.load(f)
    class_names = [label_map[str(i)] for i in range(len(label_map))]

    with open(CENTROIDS_PATH, "r") as f:
        feature_centroids = json.load(f)

    embedding_model = keras.Model(
        inputs=model.input,
        outputs=model.get_layer(EMBEDDING_LAYER_NAME).output,
        name="MangoEmbeddingExtractor",
    )

    return model, embedding_model, class_names, feature_centroids


def artifacts_available():
    return all(
        os.path.exists(p) for p in [MODEL_PATH, LABELS_PATH, CENTROIDS_PATH]
    )


# ============================================================================
# INFERENSI DUA LAPIS (CONFIDENCE THRESHOLD + FEATURE CENTROID DISTANCE)
# TIDAK DIUBAH SAMA SEKALI DARI VERSI SEBELUMNYA
# ============================================================================

def predict_mango_image(pil_image, model, embedding_model, class_names, feature_centroids):
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    from tensorflow.keras.preprocessing.image import img_to_array

    img = pil_image.convert("RGB").resize(IMG_SIZE)
    img_array = img_to_array(img)
    img_batch = np.expand_dims(img_array, axis=0)
    img_batch_pre = preprocess_input(img_batch)

    # Lapis 1: confidence & margin softmax
    probs = model.predict(img_batch_pre, verbose=0)[0]
    sorted_idx = np.argsort(probs)[::-1]
    top1_idx, top2_idx = sorted_idx[0], sorted_idx[1]
    top1_prob, top2_prob = float(probs[top1_idx]), float(probs[top2_idx])
    margin = top1_prob - top2_prob
    predicted_label = class_names[top1_idx]

    is_confident_softmax = (top1_prob >= CONFIDENCE_THRESHOLD) and (margin >= MARGIN_THRESHOLD)

    # Lapis 2: jarak fitur (embedding) ke centroid tiap kelas
    embedding = embedding_model.predict(img_batch_pre, verbose=0)[0]
    embedding = embedding / max(np.linalg.norm(embedding), 1e-10)

    dist_per_class = {}
    for cls in class_names:
        centroid = np.array(feature_centroids[cls]["centroid"])
        dist_per_class[cls] = float(np.linalg.norm(embedding - centroid))

    nearest_class = min(dist_per_class, key=dist_per_class.get)
    nearest_dist = dist_per_class[nearest_class]
    nearest_threshold = feature_centroids[nearest_class]["threshold"] * FEATURE_MARGIN_MULTIPLIER
    is_close_to_mango_features = nearest_dist <= nearest_threshold

    is_confident = is_confident_softmax and is_close_to_mango_features

    result = {
        "status": "confident" if is_confident else "uncertain",
        "label": predicted_label if is_confident else None,
        "confidence": top1_prob,
        "margin": margin,
        "feature_distance": nearest_dist,
        "feature_threshold": nearest_threshold,
        "probs": {cls: float(p) for cls, p in zip(class_names, probs)},
    }

    if not is_confident:
        if not is_close_to_mango_features:
            result["reason"] = (
                "Pola visual gambar (warna, bentuk, dan tekstur) tidak cukup mirip dengan "
                "karakteristik mangga pada data latih model."
            )
        else:
            result["reason"] = (
                "Model tidak cukup yakin untuk menentukan kategori kematangan dari gambar ini."
            )

    return result


# ============================================================================
# UTILITAS TAMPILAN
# ============================================================================

def render_svg(path, css_class="hero-illustration"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            svg_content = f.read()
        st.markdown(f'<div class="{css_class}">{svg_content}</div>', unsafe_allow_html=True)
        return True
    except FileNotFoundError:
        return False


def go_to(page_name):
    st.session_state.page = page_name


def render_navbar():
    st.markdown(
        f"""
        <div class="brand-row">
            <div class="brand-mark">{svg_icon('mango', size=20, color='#FFFFFF')}</div>
            <div>
                <div class="brand-title">MangoScan</div>
                <div class="brand-subtitle">Sistem Klasifikasi Kematangan Mangga</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Nav di-render memakai st.columns agar SELALU sejajar horizontal
    # (tidak bergantung pada dukungan CSS versi Streamlit tertentu), dengan
    # gaya tab underline yang "bergeser" ke halaman aktif — bukan tombol kotak.
    with st.container(key="navbar"):
        # Kolom terakhir sengaja dibuat lebar sebagai spacer agar tab
        # mengelompok rapat ke kiri, bukan tersebar merata di seluruh layar.
        col_ratios = [1.0] * len(NAV_ITEMS) + [6]
        cols = st.columns(col_ratios)
        for col, item in zip(cols, NAV_ITEMS):
            with col:
                is_active = st.session_state.page == item
                if st.button(
                    item,
                    key=f"nav_{item}",
                    type="primary" if is_active else "secondary",
                ):
                    go_to(item)
                    st.rerun()


# ============================================================================
# HALAMAN: BERANDA
# ============================================================================

def page_beranda():
    hero_desc = (
        "MangoScan membantu mengidentifikasi kategori kematangan buah mangga "
        "hanya dari sebuah foto. Sistem ini dibangun di atas arsitektur "
        "MobileNetV2 yang dilatih khusus untuk mengenali tiga kondisi buah: "
        "matang, mentah, dan busuk, lengkap dengan mekanisme penolakan "
        "otomatis apabila gambar yang diunggah bukan merupakan buah mangga."
    )
    hero_html = (
        '<div class="hero-banner" style="background-image: '
        "linear-gradient(180deg, rgba(20,26,15,0.12) 0%, rgba(18,26,14,0.82) 100%), "
        f"url('{HERO_IMAGE_URL}');\">"
        '<div class="hero-banner-content">'
        '<span class="hero-eyebrow">Deteksi Otomatis Berbasis Deep Learning</span>'
        '<h1>Kenali Tingkat Kematangan Mangga Secara Instan</h1>'
        f'<p>{hero_desc}</p>'
        '</div>'
        '</div>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    b1, b2, b3 = st.columns([1, 1, 2.5])
    with b1:
        if st.button("Mulai Klasifikasi", use_container_width=True, type="primary"):
            go_to("Klasifikasi")
            st.rerun()
    with b2:
        if st.button("Lihat Manfaat Mangga", use_container_width=True):
            go_to("Manfaat Buah Mangga")
            st.rerun()

    st.markdown("<div style='height:1.8rem;'></div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="stat-grid">
            <div class="stat-box">
                <span class="stat-number">{TOTAL_CATEGORIES}</span>
                <div class="stat-label">Kategori kematangan yang dikenali</div>
            </div>
            <div class="stat-box">
                <span class="stat-number">{MODEL_ACCURACY_TEXT}</span>
                <div class="stat-label">Akurasi model pada data validasi</div>
            </div>
            <div class="stat-box">
                <span class="stat-number" style="font-size:1.05rem;">MobileNetV2</span>
                <div class="stat-label">Arsitektur transfer learning</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<hr class="divider-soft">', unsafe_allow_html=True)

    st.markdown("### Tiga Kategori yang Dikenali Sistem")
    cat_cols = st.columns(3)
    for col, (key, info) in zip(cat_cols, CATEGORY_INFO.items()):
        with col:
            st.markdown(
                f"""
                <div class="soft-card">
                    <span class="category-pill" style="background:{info['accent']};">
                    {info.get('icon', '')} {info['label_id']}
                    </span>
                    <div style="color:var(--text-muted); font-size:0.88rem; line-height:1.5;">
                    {info['tagline']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ============================================================================
# HALAMAN: MANFAAT BUAH MANGGA
# ============================================================================

def page_manfaat():
    render_hero(
        eyebrow="Nutrisi & Kesehatan",
        title="Manfaat Buah Mangga bagi Tubuh",
        desc=(
            "Selain rasanya yang manis dan menyegarkan, mangga menyimpan "
            "beragam vitamin, mineral, dan antioksidan yang baik untuk tubuh."
        ),
        image_url=MANFAAT_IMAGE_URL,
        min_height=260,
    )

    benefits = [
        (
            "droplet",
            "Sumber Vitamin C yang Baik",
            "Membantu menjaga daya tahan tubuh, mendukung produksi kolagen, "
            "serta berperan sebagai antioksidan alami yang melindungi sel dari kerusakan.",
        ),
        (
            "eye",
            "Mengandung Vitamin A",
            "Berkontribusi terhadap kesehatan mata dan menjaga kondisi kulit "
            "tetap sehat dari dalam.",
        ),
        (
            "wind",
            "Kaya Serat Pangan",
            "Serat pada mangga membantu melancarkan proses pencernaan dan "
            "memberikan rasa kenyang lebih lama.",
        ),
        (
            "shield-check",
            "Mengandung Senyawa Antioksidan",
            "Senyawa seperti mangiferin dan quercetin pada mangga berperan "
            "membantu menetralkan radikal bebas dalam tubuh.",
        ),
        (
            "leaf",
            "Mendukung Kesehatan Pencernaan",
            "Kombinasi serat dan enzim alami pada mangga dapat membantu "
            "proses pencernaan makanan berlangsung lebih optimal.",
        ),
        (
            "bolt",
            "Sumber Energi Alami",
            "Kandungan gula alami pada mangga matang menjadikannya sumber "
            "energi cepat yang cocok dikonsumsi sebagai camilan sehat.",
        ),
    ]

    # PENTING: setiap baris HTML di sini sengaja TANPA indentasi menjorok.
    # Markdown menafsirkan teks yang menjorok >=4 spasi sebagai blok kode,
    # sehingga jika dibiarkan menjorok, HTML kartu akan tampil sebagai teks
    # mentah/kode alih-alih dirender (ini penyebab bug tampilan sebelumnya).
    card_blocks = []
    for icon_name, title, desc in benefits:
        card_blocks.append(
            '<div class="benefit-card">'
            f'<div class="benefit-icon">{svg_icon(icon_name, size=18)}</div>'
            f"<h4>{title}</h4>"
            f"<p>{desc}</p>"
            "</div>"
        )
    cards_html = '<div class="benefit-grid">' + "".join(card_blocks) + "</div>"
    st.markdown(cards_html, unsafe_allow_html=True)

    st.markdown('<hr class="divider-soft">', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="soft-card-tinted">
        <p style="color:var(--text-muted); font-size:0.88rem; line-height:1.6; margin:0;">
        Catatan: informasi pada halaman ini bersifat umum dan edukatif, bukan
        merupakan anjuran medis. Konsultasikan kebutuhan gizi khusus dengan
        tenaga kesehatan atau ahli gizi.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# HALAMAN: KLASIFIKASI
# (Alur & logika prediksi sepenuhnya identik dengan versi sebelumnya)
# ============================================================================

def page_klasifikasi():
    render_hero(
        eyebrow="Uji Coba Model",
        title="Klasifikasi Kematangan Mangga",
        desc=(
            "Unggah satu foto buah mangga untuk melihat prediksi kategori "
            "kematangannya. Gunakan foto dengan pencahayaan cukup dan buah "
            "yang terlihat jelas pada bingkai gambar untuk hasil terbaik."
        ),
        image_url=KLASIFIKASI_IMAGE_URL,
        min_height=260,
    )

    if not artifacts_available():
        st.warning(
            "Berkas model belum lengkap. Pastikan mango_ripeness_mobilenetv2.keras, "
            "labels.json, dan feature_centroids.json berada pada folder yang sama "
            "dengan app.py."
        )
        return

    uploaded_file = st.file_uploader(
        "Unggah gambar mangga (format JPG, JPEG, atau PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is None:
        st.markdown(
            """
            <div class="soft-card-tinted" style="text-align:center; padding:2.4rem 1rem;">
            <p style="color:var(--text-muted); margin:0;">
            Belum ada gambar yang diunggah. Pilih berkas gambar untuk memulai klasifikasi.
            </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    image = Image.open(uploaded_file)

    img_col2, result_col = st.columns([1, 1.2])
    with img_col2:
        st.image(image, caption="Gambar yang diunggah", use_container_width=True)

    with st.spinner("Menganalisis gambar..."):
        model, embedding_model, class_names, feature_centroids = load_artifacts()
        hasil = predict_mango_image(image, model, embedding_model, class_names, feature_centroids)

    with result_col:
        if hasil["status"] == "confident":
            info = CATEGORY_INFO.get(hasil["label"], {})
            st.markdown(
                f"""
                <div class="result-confident">
                    <span class="category-pill" style="background:{info.get('accent', 'var(--leaf-green)')};">
                    {info.get('icon', '')} {info.get('label_id', hasil['label'])}
                    </span>
                    <h3 style="margin: 0.3rem 0 0.1rem 0;">Kategori: {info.get('label_id', hasil['label'])}</h3>
                    <p class="mono-figure" style="color:var(--text-muted); font-size:0.85rem; margin:0 0 0.8rem 0;">
                    Tingkat keyakinan model: {hasil['confidence']*100:.2f} persen
                    </p>
                    <p style="color:var(--text-muted); font-size:0.92rem; line-height:1.6;">
                    {info.get('tagline', '') or '&nbsp;'}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if info.get("ciri"):
                st.markdown("#### Ciri-Ciri yang Umumnya Terlihat")
                for ciri in info["ciri"]:
                    st.markdown(f"- {ciri}")

            if info.get("saran"):
                st.markdown("#### Rekomendasi Penanganan")
                st.markdown(info["saran"])

        else:
            st.markdown(
                f"""
                <div class="result-uncertain">
                    <h3 style="margin: 0 0 0.3rem 0;">Model Tidak Yakin</h3>
                    <p style="color:var(--text-muted); font-size:0.92rem; line-height:1.6;">
                    Sistem tidak dapat memastikan bahwa gambar ini merupakan buah mangga,
                    atau kondisinya tidak cukup jelas untuk ditentukan kategorinya.
                    </p>
                    <p style="color:var(--text-muted); font-size:0.85rem; line-height:1.6; margin-top:0.6rem;">
                    {hasil.get('reason', '') or '&nbsp;'}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <p style="color:var(--text-muted); font-size:0.85rem; margin-top:0.8rem;">
                Coba unggah ulang dengan foto mangga yang lebih jelas, pencahayaan
                lebih merata, dan buah mengisi sebagian besar area gambar.
                </p>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("Lihat detail teknis prediksi"):
        st.markdown(
            f"""
            <p style="font-size:0.85rem; color:var(--text-muted);">
            <b>Keyakinan (top-1):</b> {hasil['confidence']*100:.2f}% &nbsp;|&nbsp;
            <b>Selisih ke kandidat kedua:</b> {hasil['margin']*100:.2f}%<br>
            <b>Jarak fitur ke centroid terdekat:</b> {hasil['feature_distance']:.4f} &nbsp;|&nbsp;
            <b>Ambang batas jarak fitur:</b> {hasil['feature_threshold']:.4f}
            </p>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("Probabilitas per kategori:")
        for cls, p in hasil["probs"].items():
            label_id = CATEGORY_INFO.get(cls, {}).get("label_id", cls)
            st.progress(min(max(p, 0.0), 1.0), text=f"{label_id}: {p*100:.2f}%")


# ============================================================================
# HALAMAN: KONTAK
# ============================================================================

def page_kontak():
    render_hero(
        eyebrow="Identitas & Pengembang",
        title="Kontak dan Informasi Sistem",
        desc=(
            "Detail identitas sistem, pengembang, teknologi, dan dataset "
            "yang digunakan dalam membangun MangoScan."
        ),
        image_url=None,
        min_height=220,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="soft-card">
                <h4 style="margin-top:0;">Identitas Sistem</h4>
                <p style="color:var(--text-muted); font-size:0.92rem; line-height:1.8;">
                <b>Nama Sistem</b><br>MangoScan &ndash; Sistem Klasifikasi Tingkat Kematangan Buah Mangga<br><br>
                <b>Versi</b><br>1.0.0<br><br>
                <b>Arsitektur Model</b><br>{MODEL_ARCHITECTURE_TEXT}<br><br>
                <b>Jumlah Kategori</b><br>{TOTAL_CATEGORIES} kategori (Matang, Mentah, Busuk)<br><br>
                <b>Akurasi Model</b><br>{MODEL_ACCURACY_TEXT}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="soft-card">
                <h4 style="margin-top:0;">Informasi Pengembang</h4>
                <p style="color:var(--text-muted); font-size:0.92rem; line-height:1.8;">
                <b>Nama Pengembang</b><br>Charina Zalfaa S<br><br>
                <b>Institusi / Program Studi</b><br>Informatika<br><br>
                <b>Email</b><br>charinazalfaa01@gmail.com<br><br>
                <b>Tujuan Pengembangan</b><br>
                Dikembangkan sebagai proyek klasifikasi citra untuk membantu
                mengenali tingkat kematangan buah mangga secara otomatis.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Teknologi yang Digunakan")
    tech_cols = st.columns(4)
    tech_items = [
        ("code", "Python", "Bahasa pemrograman utama"),
        ("cpu", "TensorFlow / Keras", "Pelatihan dan inferensi model"),
        ("window", "Streamlit", "Antarmuka aplikasi web"),
        ("smartphone", "MobileNetV2", "Backbone arsitektur model"),
    ]
    for col, (icon_name, name, desc) in zip(tech_cols, tech_items):
        with col:
            st.markdown(
                f"""
                <div class="soft-card" style="min-height:132px;">
                    <div style="color:var(--leaf-green-deep); margin-bottom:0.5rem;">{svg_icon(icon_name, size=22)}</div>
                    <b style="font-size:0.92rem;">{name}</b>
                    <p style="color:var(--text-muted); font-size:0.8rem; margin-top:0.3rem;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Dataset")
    st.markdown(
        """
        <div class="soft-card-tinted">
        <p style="color:var(--text-muted); font-size:0.92rem; line-height:1.7; margin:0;">
        Model dilatih menggunakan kumpulan citra buah mangga yang bersumber dari platform kaggle, dikelompokkan
        ke dalam tiga kategori kematangan: <b>Ripe (Matang)</b>, <b>Unripe (Mentah)</b>,
        dan <b>Rotten (Busuk)</b>. Data dibagi menjadi subset pelatihan dan validasi,
        kemudian melalui teknik augmentasi (rotasi, flip, zoom, dan
        perubahan kontras) untuk meningkatkan kemampuan generalisasi model.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# FOOTER
# ============================================================================

def render_footer():
    st.markdown(
        """
        <div class="footer-note">
        MangoScan &middot; Sistem Klasifikasi Kematangan Mangga &middot; Dibangun dengan Streamlit dan TensorFlow
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# ENTRY POINT
# ============================================================================

def main():
    st.set_page_config(
        page_title="MangoScan - Klasifikasi Kematangan Mangga",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    if "page" not in st.session_state:
        st.session_state.page = "Beranda"

    inject_css()
    render_navbar()

    pages = {
        "Beranda": page_beranda,
        "Manfaat Buah Mangga": page_manfaat,
        "Klasifikasi": page_klasifikasi,
        "Kontak": page_kontak,
    }
    pages[st.session_state.page]()

    render_footer()


if __name__ == "__main__":
    main()