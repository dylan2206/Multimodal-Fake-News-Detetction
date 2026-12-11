import re
import io
from pathlib import Path

import cv2
import easyocr
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import torch
import torchvision.models as models
import torchvision.transforms as transforms

from PIL import Image, ImageStat
from transformers import AutoModel, AutoTokenizer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NewsGuard AI",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS - DARK GRAY THEME
# ============================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: #252a32;
    color: #edf1f5;
}

/* Main container */
.main .block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #1c222b;
}

/* General text */
.stApp p,
.stApp label,
.stApp span,
.stApp li {
    color: #e1e7ee;
}

/* Headings */
h1, h2, h3 {
    color: #f1f5f9 !important;
}

/* Hero */
.hero-box {
    background: linear-gradient(
        120deg,
        #142b45,
        #294e70
    );
    padding: 36px;
    border-radius: 18px;
    margin-bottom: 25px;
    border: 1px solid #405d78;
}

.hero-title {
    color: #ffffff !important;
    font-size: 34px;
    font-weight: 800;
}

.hero-subtitle {
    color: #dce7f2 !important;
    font-size: 16px;
    line-height: 1.7;
}

/* Section headings */
.section-title {
    color: #e8eef5 !important;
    font-size: 23px;
    font-weight: 750;
    margin-top: 20px;
    margin-bottom: 12px;
}

/* Result cards */
.result-card {
    background: #353c47;
    border: 1px solid #596779;
    border-radius: 15px;
    padding: 22px;
    min-height: 190px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.18);
}

.result-model {
    color: #c3ceda !important;
    font-size: 14px;
    font-weight: 700;
}

.result-label {
    font-size: 23px;
    font-weight: 800;
    margin-top: 15px;
    margin-bottom: 18px;
}

.result-hoax {
    color: #ff7777 !important;
}

.result-nonhoax {
    color: #55d6a0 !important;
}

.probability-track {
    height: 10px;
    width: 100%;
    background: #222832;
    border-radius: 20px;
    overflow: hidden;
    margin-top: 8px;
}

.probability-fill {
    height: 10px;
    border-radius: 20px;
}

/* Info panels */
.info-panel {
    background: #353c47;
    border: 1px solid #4b5665;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 12px;
}

/* Input areas */
.stTextArea textarea {
    background: #343c48 !important;
    color: #f1f5f9 !important;
    border: 1px solid #596779 !important;
}

.stTextInput input {
    background: #343c48 !important;
    color: #f1f5f9 !important;
}


/* Upload section spacing */
[data-testid="stFileUploader"] {
    background: #353c47;
    border: 1px solid #4b5665;
    border-radius: 14px;
    padding: 16px 20px !important;
}

/* Upload label */
[data-testid="stFileUploader"] label {
    padding-left: 8px !important;
    color: #e1e7ee !important;
    font-weight: 600;
}

/* Upload dropzone */
[data-testid="stFileUploaderDropzone"] {
    background: #292f39 !important;
    border-radius: 10px;
    border: 1px dashed #64748b !important;
}

/* Upload text */
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small {
    color: #dce3eb !important;
}


/* File uploader */
[data-testid="stFileUploader"] {
    background: #353c47;
    border: 1px solid #4b5665;
    border-radius: 12px;
}

/* Footer */
.footer {
    text-align: center;
    color: #aab5c2;
    padding: 25px 0 10px 0;
    font-size: 13px;
}

/* Buttons */
.stButton > button {
    border-radius: 10px;
    min-height: 45px;
    font-weight: 650;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background: #353c47;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. PATH AND DEVICE
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "deployment_models"

INDOBERT_DIR = MODEL_DIR / "indobert"
TOKENIZER_DIR = MODEL_DIR / "indobert_tokenizer"

RESNET_PATH = MODEL_DIR / "resnet18.pth"

MULTIMODAL_PATH = MODEL_DIR / "multimodal_model.keras"
INDOBERT_CLASSIFIER_PATH = MODEL_DIR / "indobert_classifier.keras"
RESNET_CLASSIFIER_PATH = MODEL_DIR / "resnet_classifier.keras"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

THRESHOLD = 0.5


# ============================================================
# 4. IMAGE TRANSFORM
# MUST MATCH TRAINING NOTEBOOK
# ============================================================

image_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 5. TEXT CLEANING
# ============================================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    text = re.sub(
        r"@\w+",
        " ",
        text
    )

    text = re.sub(
        r"#",
        "",
        text
    )

    text = re.sub(
        r"[^a-zA-Z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# 6. LOAD MODEL COMPONENTS
# ============================================================

@st.cache_resource
def load_components():

    required_paths = [
        INDOBERT_DIR,
        TOKENIZER_DIR,
        RESNET_PATH,
        MULTIMODAL_PATH
    ]

    missing = [
        str(path)
        for path in required_paths
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "File model berikut belum ditemukan:\n"
            + "\n".join(missing)
        )

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        str(TOKENIZER_DIR),
        local_files_only=True
    )

    # IndoBERT
    indobert = AutoModel.from_pretrained(
        str(INDOBERT_DIR),
        local_files_only=True
    ).to(DEVICE)

    indobert.eval()

    # ResNet-18
    resnet = models.resnet18(
        weights=None
    )

    resnet.fc = torch.nn.Identity()

    state_dict = torch.load(
        RESNET_PATH,
        map_location=DEVICE
    )

    resnet.load_state_dict(state_dict)

    resnet = resnet.to(DEVICE)
    resnet.eval()

    # Multimodal classifier
    multimodal_model = tf.keras.models.load_model(
        str(MULTIMODAL_PATH),
        compile=False
    )

    # Optional IndoBERT classifier
    indobert_classifier = None

    if INDOBERT_CLASSIFIER_PATH.exists():

        indobert_classifier = tf.keras.models.load_model(
            str(INDOBERT_CLASSIFIER_PATH),
            compile=False
        )

    # Optional ResNet classifier
    resnet_classifier = None

    if RESNET_CLASSIFIER_PATH.exists():

        resnet_classifier = tf.keras.models.load_model(
            str(RESNET_CLASSIFIER_PATH),
            compile=False
        )

    # EasyOCR
    reader = easyocr.Reader(
        ["id", "en"],
        gpu=False
    )

    return {
        "tokenizer": tokenizer,
        "indobert": indobert,
        "resnet": resnet,
        "multimodal": multimodal_model,
        "indobert_classifier": indobert_classifier,
        "resnet_classifier": resnet_classifier,
        "reader": reader
    }


# ============================================================
# 7. IMAGE QUALITY CHECK
# ============================================================

def check_image_quality(image):

    gray = np.array(
        image.convert("L")
    )

    width, height = image.size

    sharpness = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    contrast = ImageStat.Stat(
        image.convert("L")
    ).stddev[0]

    warnings = []

    if width < 500 or height < 300:
        warnings.append(
            "Resolusi gambar relatif kecil."
        )

    if sharpness < 50:
        warnings.append(
            "Gambar mungkin buram atau kurang tajam."
        )

    if contrast < 25:
        warnings.append(
            "Kontras gambar relatif rendah."
        )

    return warnings


# ============================================================
# 8. OCR WITH IMAGE ENHANCEMENT
# ============================================================

def extract_ocr_text(image, reader):

    image_rgb = np.array(
        image.convert("RGB")
    )

    height, width = image_rgb.shape[:2]

    # Upscaling
    scale = max(
        1.0,
        1600 / max(width, height)
    )

    resized = cv2.resize(
        image_rgb,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    # Grayscale
    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_RGB2GRAY
    )

    # Contrast enhancement
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # Adaptive threshold
    threshold_image = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    candidates = [
        image_rgb,
        cv2.cvtColor(
            enhanced,
            cv2.COLOR_GRAY2RGB
        ),
        cv2.cvtColor(
            threshold_image,
            cv2.COLOR_GRAY2RGB
        )
    ]

    best_result = None
    best_confidence = -1

    for candidate in candidates:

        results = reader.readtext(
            candidate,
            detail=1,
            paragraph=False,
            decoder="beamsearch",
            text_threshold=0.6,
            low_text=0.3,
            link_threshold=0.4,
            mag_ratio=1.5
        )

        valid_results = [
            item for item in results
            if len(item) >= 3 and item[1].strip()
        ]

        if not valid_results:
            continue

        confidence = float(
            np.mean([
                item[2]
                for item in valid_results
            ])
        )

        if confidence > best_confidence:

            best_confidence = confidence
            best_result = valid_results

    if best_result is None:
        return ""

    raw_text = " ".join(
        item[1]
        for item in best_result
    )

    return raw_text


# ============================================================
# 9. INDOBERT FEATURE EXTRACTION
# ============================================================

def extract_text_feature(
    text,
    tokenizer,
    indobert
):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    indobert.eval()

    with torch.no_grad():

        outputs = indobert(
            **inputs
        )

        features = (
            outputs.last_hidden_state[:, 0, :]
        )

    return (
        features.cpu()
        .numpy()
        .astype(np.float32)
    )


# ============================================================
# 10. RESNET-18 FEATURE EXTRACTION
# ============================================================

def extract_image_feature(
    image,
    resnet
):

    image_tensor = image_transform(
        image.convert("RGB")
    ).unsqueeze(0).to(DEVICE)

    resnet.eval()

    with torch.no_grad():

        features = resnet(
            image_tensor
        )

    return (
        features.cpu()
        .numpy()
        .astype(np.float32)
    )


# ============================================================
# 11. CLASSIFIER PREDICTION
# ============================================================

def predict_classifier(model, features):

    output = model.predict(
        features,
        verbose=0
    )

    probability = float(
        np.asarray(output).reshape(-1)[0]
    )

    if not np.isfinite(probability):
        raise ValueError(
            "Model menghasilkan keluaran tidak valid."
        )

    if not 0 <= probability <= 1:
        raise ValueError(
            "Keluaran model bukan nilai sigmoid yang valid."
        )

    prediction = (
        "Hoax"
        if probability >= THRESHOLD
        else "Non-Hoax"
    )

    return {
        "prediction": prediction,
        "hoax_score": probability,
        "nonhoax_score": 1 - probability
    }


# ============================================================
# 12. CROSS-MODAL EXPLANATION
# ============================================================

def generate_explanation(results):

    text_result = results["IndoBERT-only"]
    image_result = results["ResNet-18-only"]
    multimodal_result = results["Multimodal"]

    explanations = []

    if text_result is not None and image_result is not None:

        if (
            text_result["prediction"]
            == image_result["prediction"]
        ):

            explanations.append(
                "Model berbasis teks dan model berbasis gambar "
                "menghasilkan klasifikasi yang searah."
            )

        else:

            explanations.append(
                "Model berbasis teks dan gambar menghasilkan "
                "klasifikasi yang berbeda. Sampel ini memerlukan "
                "pemeriksaan lebih lanjut."
            )

    else:

        explanations.append(
            "Perbandingan lengkap antar-modalitas belum tersedia "
            "karena classifier unimodal belum dimuat."
        )

    if multimodal_result["prediction"] == "Hoax":

        explanations.append(
            "Model multimodal mengklasifikasikan sampel sebagai "
            "Hoax berdasarkan gabungan fitur teks dan gambar."
        )

    else:

        explanations.append(
            "Model multimodal mengklasifikasikan sampel sebagai "
            "Non-Hoax berdasarkan gabungan fitur teks dan gambar."
        )

    explanations.append(
        "Perbedaan prediksi antar-model tidak otomatis "
        "membuktikan bahwa caption dan gambar tidak konsisten."
    )

    return explanations


# ============================================================
# 13. COMPLETE ANALYSIS
# ============================================================

def analyze_news(image, corrected_text, components):

    cleaned_text = clean_text(
        corrected_text
    )

    if not cleaned_text:
        raise ValueError(
            "Teks berita kosong. Periksa hasil OCR."
        )

    # Text feature
    text_features = extract_text_feature(
        cleaned_text,
        components["tokenizer"],
        components["indobert"]
    )

    # Image feature
    image_features = extract_image_feature(
        image,
        components["resnet"]
    )

    if text_features.shape != (1, 768):
        raise ValueError(
            f"Dimensi IndoBERT tidak sesuai: {text_features.shape}"
        )

    if image_features.shape != (1, 512):
        raise ValueError(
            f"Dimensi ResNet-18 tidak sesuai: {image_features.shape}"
        )

    # Feature fusion
    multimodal_features = np.concatenate(
        [text_features, image_features],
        axis=1
    ).astype(np.float32)

    if multimodal_features.shape != (1, 1280):
        raise ValueError(
            "Dimensi fitur multimodal tidak sesuai."
        )

    results = {
        "IndoBERT-only": None,
        "ResNet-18-only": None,
        "Multimodal": None
    }

    if components["indobert_classifier"] is not None:

        results["IndoBERT-only"] = predict_classifier(
            components["indobert_classifier"],
            text_features
        )

    if components["resnet_classifier"] is not None:

        results["ResNet-18-only"] = predict_classifier(
            components["resnet_classifier"],
            image_features
        )

    results["Multimodal"] = predict_classifier(
        components["multimodal"],
        multimodal_features
    )

    explanations = generate_explanation(
        results
    )

    return {
        "results": results,
        "explanations": explanations,
        "cleaned_text": cleaned_text
    }


# ============================================================
# 14. RESULT CARD
# ============================================================

def render_result_card(model_name, result):

    if result is None:
        html = (
            '<div class="result-card">'
            '<div class="result-model">' + model_name + '</div>'
            '<div class="result-label result-muted">'
            'Belum tersedia'
            '</div>'
            '<p>Classifier belum ditemukan.</p>'
            '</div>'
        )

        st.markdown(html, unsafe_allow_html=True)
        return

    hoax_score = result["hoax_score"] * 100
    nonhoax_score = result["nonhoax_score"] * 100

    if result["prediction"] == "Hoax":
        label_class = "result-hoax"
        label_text = "⚠ HOAX"
    else:
        label_class = "result-nonhoax"
        label_text = "✓ NON-HOAX"

    html = (
        '<div class="result-card">'

        '<div class="result-model">'
        + model_name +
        '</div>'

        '<div class="result-label ' + label_class + '">'
        + label_text +
        '</div>'

        '<div style="margin-top:18px;">'

        '<div style="display:flex;justify-content:space-between;'
        'color:#c3ceda;font-size:13px;">'
        '<span>Hoax</span>'
        '<b>' + f'{hoax_score:.2f}%' + '</b>'
        '</div>'

        '<div class="probability-track">'
        '<div class="probability-fill" style="width:'
        + f'{hoax_score:.2f}' +
        '%;background:#e16b65;"></div>'
        '</div>'

        '</div>'

        '<div style="margin-top:13px;">'

        '<div style="display:flex;justify-content:space-between;'
        'color:#c3ceda;font-size:13px;">'
        '<span>Non-Hoax</span>'
        '<b>' + f'{nonhoax_score:.2f}%' + '</b>'
        '</div>'

        '<div class="probability-track">'
        '<div class="probability-fill" style="width:'
        + f'{nonhoax_score:.2f}' +
        '%;background:#55d6a0;"></div>'
        '</div>'

        '</div>'

        '</div>'
    )

    st.markdown(
        html,
        unsafe_allow_html=True
    )


# ============================================================
# 15. SESSION STATE
# ============================================================

if "ocr_text" not in st.session_state:
    st.session_state.ocr_text = ""

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "history" not in st.session_state:
    st.session_state.history = []

if "image_key" not in st.session_state:
    st.session_state.image_key = None


# ============================================================
# 16. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📰 NewsGuard AI")

    st.caption(
        "Multimodal Fake News Detection"
    )

    st.divider()

    st.markdown("### Arsitektur Sistem")

    st.markdown(
        """
        **Text Modality**

        - OCR
        - IndoBERT
        - CLS Embedding

        **Image Modality**

        - Image Preprocessing
        - ResNet-18
        - Visual Embedding

        **Multimodal Fusion**

        - Feature Concatenation
        - Neural Network Classifier
        """
    )

    st.divider()

    st.markdown("### Informasi Sistem")

    st.write("**Text Encoder:** IndoBERT")

    st.write("**Image Encoder:** ResNet-18")

    st.write("**Fusion:** Feature-Level Fusion")

    st.write("**Classification:** Binary Classification")

    st.divider()

    st.caption(
        "Prototipe penelitian akademik. "
        "Hasil bukan pengganti verifikasi fakta."
    )


# ============================================================
# 17. HERO HEADER
# ============================================================

st.markdown("""
<style>
.hero-box {
    background: linear-gradient(120deg, #142b45, #294e70);
    padding: 36px;
    border-radius: 18px;
    margin-bottom: 25px;
    border: 1px solid #405d78;
}

.hero-title {
    color: #ffffff;
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 12px;
}

.hero-subtitle {
    color: #e0e9f2;
    font-size: 16px;
    line-height: 1.7;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)

# HTML dibuat tanpa indentasi agar tidak terbaca sebagai code block
hero_html = (
    '<div class="hero-box">'
    '<div class="hero-title">📰 NewsGuard AI</div>'
    '<div class="hero-subtitle">'
    'Multimodal Fake News Detection System'
    '</div>'
    '<div class="hero-subtitle">'
    'Analisis konsistensi informasi berita melalui '
    'representasi teks dan gambar menggunakan IndoBERT '
    'dan ResNet-18.'
    '</div>'
    '</div>'
)

st.markdown(
    hero_html,
    unsafe_allow_html=True
)


# ============================================================
# 18. LOAD COMPONENTS
# ============================================================

try:

    with st.spinner(
        "Memuat model dan komponen analisis..."
    ):

        components = load_components()

        st.info(
        "Sistem berhasil dimuat dan siap digunakan."
    )

    if components["indobert_classifier"] is None:
        st.warning(
            "Classifier IndoBERT-only belum tersedia."
        )

    if components["resnet_classifier"] is None:
        st.warning(
            "Classifier ResNet-18-only belum tersedia."
        )

except Exception as error:

    st.error(
        "Gagal memuat model. Periksa folder deployment_models."
    )

    st.exception(error)

    st.stop()


# ============================================================
# 19. UPLOAD IMAGE
# ============================================================

st.markdown(
    """
    <div style="
        color:#f1f5f9;
        font-size:24px;
        font-weight:750;
        margin:25px 0 15px 8px;
    ">
        🖼️ Unggah Gambar Berita
    </div>
    """,
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Pilih gambar berita untuk dianalisis",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    current_image_key = (
        uploaded_file.name,
        uploaded_file.getvalue()
    )

    if st.session_state.image_key != uploaded_file.name:

        st.session_state.image_key = uploaded_file.name
        st.session_state.ocr_text = ""
        st.session_state.analysis_result = None

    image = Image.open(
        io.BytesIO(uploaded_file.getvalue())
    ).convert("RGB")

    st.markdown("""
    <style>
    .image-preview-title {
        color: #f1f5f9;
        text-align: center;
        font-size: 20px;
        font-weight: 700;
        margin: 20px 0;
    }
    
    [data-testid="stImage"] {
        display: flex;
        justify-content: center;
    }
    
    [data-testid="stImage"] img {
        border-radius: 14px;
        border: 1px solid #596779;
        max-height: 550px;
        object-fit: contain;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown(
        '<div class="image-preview-title">'
        'Preview Gambar Berita'
        '</div>',
        unsafe_allow_html=True
    )
    
    # Membuat tiga kolom agar gambar berada di tengah
    left_space, center_image, right_space = st.columns(
        [1, 2, 1]
    )
    
    with center_image:
        st.image(
            image,
            caption="Gambar berita yang akan dianalisis",
            use_container_width=True
        )
    
    # Pemeriksaan kualitas gambar
    st.markdown("### Pemeriksaan Kualitas Gambar")
    
    quality_warnings = check_image_quality(image)
    
    if quality_warnings:
        for warning in quality_warnings:
            st.warning(warning)
    else:
        st.success(
            "Tidak ditemukan peringatan kualitas gambar."
        )


        if quality_warnings:

            st.warning(
                "Terdapat beberapa hal yang perlu diperhatikan:"
            )

            for warning in quality_warnings:
                st.write("• " + warning)

        else:

            st.success(
                "Tidak ditemukan peringatan kualitas gambar."
            )

        st.info(
            "Gunakan gambar yang menampilkan teks dan "
            "elemen visual secara jelas."
        )

    # OCR
    if st.button(
        "✨ Ekstrak Teks dari Gambar",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            "Membaca tulisan pada gambar..."
        ):

            st.session_state.ocr_text = extract_ocr_text(
                image,
                components["reader"]
            )

            st.session_state.analysis_result = None

    # OCR review
    if st.session_state.ocr_text:

        st.divider()

        st.markdown(
            '<div class="section-title">Pemeriksaan Hasil OCR</div>',
            unsafe_allow_html=True
        )

        st.info(
            "Periksa teks hasil OCR. Kamu dapat mengoreksi "
            "kesalahan pembacaan sebelum analisis dilakukan."
        )

        corrected_text = st.text_area(
            "Teks hasil OCR",
            value=st.session_state.ocr_text,
            height=200,
            key="corrected_ocr"
        )

        st.caption(
            "Teks yang sudah diperbaiki akan diteruskan "
            "ke IndoBERT dan model multimodal."
        )

        # Run analysis
        if st.button(
            "🚀 Mulai Analisis Multimodal",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Mengekstraksi fitur dan melakukan klasifikasi..."
                ):

                    result = analyze_news(
                        image,
                        corrected_text,
                        components
                    )

                st.session_state.analysis_result = result

                st.session_state.history.append({
                    "Nama File": uploaded_file.name,
                    "Prediksi Multimodal": (
                        result["results"]["Multimodal"]["prediction"]
                    )
                })

            except Exception as error:

                st.error(
                    "Analisis gagal dilakukan."
                )

                st.exception(error)

    
    # ============================================================
    # 20. DISPLAY RESULTS
    # ============================================================
    
    if st.session_state.analysis_result is not None:
    
        result = st.session_state.analysis_result
    
        results = result["results"]
    
        st.divider()
    
        st.markdown(
            '<div class="section-title">Hasil Analisis Model</div>',
            unsafe_allow_html=True
        )
    
        st.caption(
            "Perbandingan hasil klasifikasi berdasarkan "
            "masing-masing representasi fitur."
        )
    
        columns = st.columns(3, gap="medium")
    
        model_names = [
            "IndoBERT-only",
            "ResNet-18-only",
            "Multimodal"
        ]
    
        for column, model_name in zip(
            columns,
            model_names
        ):
    
            with column:
    
                render_result_card(
                    model_name,
                    results[model_name]
                )
    
        st.caption(
            "Persentase merupakan skor keluaran classifier untuk "
            "masing-masing kelas, bukan jaminan kebenaran berita."
        )
    
        import json
        
        EVALUATION_PATH = MODEL_DIR / "evaluation_results.json"
    
        if EVALUATION_PATH.exists():
        
            with open(EVALUATION_PATH, "r") as file:
                evaluation_data = json.load(file)
        
            st.markdown(
                '<div class="section-title">'
                'Performa Training dan Testing'
                '</div>',
                unsafe_allow_html=True
            )
        
            st.caption(
                "Pilih model untuk melihat performa training, "
                "validation, dan testing."
            )
        
            # Dropdown dengan default Multimodal
            selected_model = st.selectbox(
                "Pilih Model",
                [
                    "Multimodal",
                    "IndoBERT-only",
                    "ResNet-18-only"
                ],
                index=0,
                key="performance_model"
            )
        
            metrics = evaluation_data.get(selected_model)
        
            if metrics is not None:
        
                st.markdown(f"### {selected_model}")
        
                # TRAINING DAN VALIDATION
                col1, col2 = st.columns(2, gap="large")
        
                with col1:
                    st.markdown("**Training**")
        
                    st.metric(
                        "Training Accuracy",
                        f"{metrics['train_accuracy'][-1] * 100:.2f}%"
                    )
        
                    st.metric(
                        "Training Loss",
                        f"{metrics['train_loss'][-1]:.4f}"
                    )
        
                with col2:
                    st.markdown("**Validation**")
        
                    st.metric(
                        "Validation Accuracy",
                        f"{metrics['val_accuracy'][-1] * 100:.2f}%"
                    )
        
                    st.metric(
                        "Validation Loss",
                        f"{metrics['val_loss'][-1]:.4f}"
                    )
        
                # TESTING PERFORMANCE
                st.markdown("### Testing Performance")
        
                c1, c2, c3, c4 = st.columns(4)
        
                c1.metric(
                    "Accuracy",
                    f"{metrics['accuracy'] * 100:.2f}%"
                )
        
                c2.metric(
                    "Precision",
                    f"{metrics['precision'] * 100:.2f}%"
                )
        
                c3.metric(
                    "Recall",
                    f"{metrics['recall'] * 100:.2f}%"
                )
        
                c4.metric(
                    "F1-Score",
                    f"{metrics['f1_score'] * 100:.2f}%"
                )
        
                # ACCURACY HISTORY
                st.markdown("### Accuracy History")
        
                accuracy_df = pd.DataFrame({
                    "Epoch": range(
                        1,
                        len(metrics["train_accuracy"]) + 1
                    ),
                    "Training Accuracy": metrics["train_accuracy"],
                    "Validation Accuracy": metrics["val_accuracy"]
                }).set_index("Epoch")
        
                st.line_chart(
                    accuracy_df,
                    use_container_width=True
                )
        
                # LOSS HISTORY
                st.markdown("### Loss History")
        
                loss_df = pd.DataFrame({
                    "Epoch": range(
                        1,
                        len(metrics["train_loss"]) + 1
                    ),
                    "Training Loss": metrics["train_loss"],
                    "Validation Loss": metrics["val_loss"]
                }).set_index("Epoch")
        
                st.line_chart(
                    loss_df,
                    use_container_width=True
                )
        
            else:
                st.warning(
                    f"Data evaluasi {selected_model} belum tersedia."
                )
        
        else:
            st.warning(
                "File evaluation_results.json belum ditemukan."
            )


# ========================================================
# 21. MAIN MULTIMODAL RESULT
# ========================================================


def generate_prediction_explanation(results):

    indobert_result = results.get("IndoBERT-only")
    resnet_result = results.get("ResNet-18-only")
    multimodal_result = results.get("Multimodal")

    if multimodal_result is None:
        raise ValueError("Hasil prediksi multimodal tidak tersedia.")

    final_prediction = multimodal_result["prediction"]
    hoax_score = multimodal_result["hoax_score"] * 100
    nonhoax_score = multimodal_result["nonhoax_score"] * 100

    # Kesimpulan multimodal
    if final_prediction == "Hoax":
        conclusion_title = "Indikasi Hoax"
    else:
        conclusion_title = "Indikasi Non-Hoax"

    conclusion_text = (
        f"Model multimodal mengklasifikasikan berita sebagai "
        f"{final_prediction}. Skor keluaran kelas Hoax sebesar "
        f"{hoax_score:.2f}%, sedangkan kelas Non-Hoax sebesar "
        f"{nonhoax_score:.2f}%. Hasil ini merupakan prediksi "
        f"berdasarkan pola yang dipelajari model dan bukan "
        f"verifikasi faktual terhadap berita."
    )

    # Analisis antar-modalitas
    if indobert_result is not None and resnet_result is not None:

        text_prediction = indobert_result["prediction"]
        image_prediction = resnet_result["prediction"]

        if text_prediction == image_prediction:
            modality_title = "Keluaran Klasifikasi Searah"
            modality_text = (
                f"IndoBERT menghasilkan kelas {text_prediction}, "
                f"dan ResNet-18 menghasilkan kelas {image_prediction}. "
                f"Kedua model unimodal memberikan keluaran yang sama. "
                f"Namun, kesamaan prediksi belum membuktikan bahwa "
                f"caption dan gambar memiliki kesesuaian semantik."
            )
        else:
            modality_title = "Perbedaan Keluaran Antar-Modalitas"
            modality_text = (
                f"IndoBERT menghasilkan kelas {text_prediction}, "
                f"sedangkan ResNet-18 menghasilkan kelas "
                f"{image_prediction}. Kedua model memberikan "
                f"keluaran berbeda sehingga sampel perlu diperiksa "
                f"lebih lanjut. Model multimodal menghasilkan "
                f"kelas akhir {final_prediction}."
            )

        explanation_text = (
            f"IndoBERT yang memproses informasi teks menghasilkan "
            f"klasifikasi {text_prediction}, sedangkan ResNet-18 "
            f"yang memproses informasi visual menghasilkan "
            f"klasifikasi {image_prediction}. Setelah kedua fitur "
            f"digabungkan, model multimodal menghasilkan klasifikasi "
            f"{final_prediction}. {modality_text} "
            f"Prediksi ini tetap perlu dibandingkan dengan sumber "
            f"berita dan konteks aslinya."
        )

    else:
        modality_title = "Analisis Antar-Modalitas Terbatas"
        modality_text = (
            "Classifier IndoBERT-only atau ResNet-18-only belum "
            "tersedia sehingga perbandingan kedua model unimodal "
            "belum dapat dilakukan."
        )

        explanation_text = (
            f"{conclusion_text} Perbandingan dengan model unimodal "
            f"belum dapat dilakukan karena classifier pendukung "
            f"belum tersedia."
        )

    return {
        "conclusion_title": conclusion_title,
        "conclusion_text": conclusion_text,
        "modality_title": modality_title,
        "modality_text": modality_text,
        "explanation_text": explanation_text
    }

if st.session_state.analysis_result is not None:

    result = st.session_state.analysis_result
    results = result["results"]

    explanation = generate_prediction_explanation(results)

    # --------------------------------------------------------
    # KESIMPULAN MODEL MULTIMODAL
    # --------------------------------------------------------

    st.divider()
    st.markdown("## Kesimpulan Model Multimodal")
    
    prediction_label = str(
        results["Multimodal"]["prediction"]
    ).strip().lower()
    
    if prediction_label in ["hoax", "1"]:
        conclusion_bg = "#642f35"
        conclusion_border = "#bd505b"
        conclusion_text_color = "#ffe8e8"
    else:
        conclusion_bg = "#245c45"
        conclusion_border = "#398565"
        conclusion_text_color = "#e8fff2"
    
    st.markdown(
        f"""
        <div style="
            background-color:{conclusion_bg};
            border:1px solid {conclusion_border};
            border-radius:14px;
            padding:22px;
            color:{conclusion_text_color};
            line-height:1.8;
            margin-bottom:20px;
        ">
            <h4 style="margin-top:0;color:#ffffff;">
                {explanation['conclusion_title']}
            </h4>
            <p style="margin-bottom:0;">
                {explanation['conclusion_text']}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # ANALISIS ANTAR-MODALITAS
    # --------------------------------------------------------

    st.markdown("## Analisis Antar-Modalitas")

    st.markdown(
        f"""
        <div style="
            background:#353c47;
            border:1px solid #596779;
            border-radius:14px;
            padding:22px;
            color:#e1e7ee;
            line-height:1.8;
        ">
            <h4 style="margin-top:0;color:#ffffff;">
                {explanation['modality_title']}
            </h4>
            <p style="margin-bottom:0;">
                {explanation['modality_text']}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # PENJELASAN HASIL PREDIKSI
    # --------------------------------------------------------

    st.markdown("## Penjelasan Hasil Prediksi")

    st.markdown(
        f"""
        <div style="
            background:#294e70;
            border:1px solid #496d8c;
            border-radius:14px;
            padding:22px;
            color:#ffffff;
            line-height:1.9;
        ">
            {explanation['explanation_text']}
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # OCR RESULT
    # --------------------------------------------------------

    st.markdown(
        '<div style="height:20px;"></div>',
        unsafe_allow_html=True
    )
    
    with st.expander("Lihat teks yang dianalisis"):
        st.write(result.get("cleaned_text", "Teks tidak tersedia."))

    # --------------------------------------------------------
    # RESPONSIBLE AI NOTICE
    # --------------------------------------------------------

    st.divider()

    st.markdown("### Catatan dan Batasan Sistem")

    st.warning(
        """
        - Hasil klasifikasi merupakan keluaran model berdasarkan
        pola yang dipelajari dari dataset penelitian.

        - Prediksi Hoax tidak otomatis membuktikan bahwa berita
        tersebut palsu. Prediksi Non-Hoax juga tidak menjamin
        bahwa berita tersebut benar.

        - Persentase yang ditampilkan merupakan skor keluaran
        sigmoid classifier dan belum tentu terkalibrasi sebagai
        probabilitas faktual.

        - Periksa kembali sumber berita, tanggal publikasi,
        konteks gambar, dan informasi pendukung.
        """
    )


# ============================================================
# 22. ANALYSIS HISTORY
# ============================================================

st.divider()

st.markdown(
    '<div class="section-title">History Analisis</div>',
    unsafe_allow_html=True
)

if st.session_state.history:

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Download History Analisis",
        data=csv_data,
        file_name="riwayat_analisis.csv",
        mime="text/csv"
    )

    if st.button("Hapus History Analisis"):
        st.session_state.history = []
        st.rerun()

else:

    st.caption("Belum ada History analisis.")


# ============================================================
# 23. FOOTER
# ============================================================

footer_html = (
    '<div style="'
    'background:#1c222b;'
    'border:1px solid #414b58;'
    'border-radius:14px;'
    'padding:25px;'
    'text-align:center;'
    'margin-top:30px;'
    '">'
    '<div style="color:#ffffff;font-size:18px;font-weight:800;">'
    'NewsGuard AI'
    '</div>'
    '<div style="color:#c5ced9;margin-top:10px;">'
    'Deteksi Berita Hoaks Berbasis Multimodal Deep Learning'
    '</div>'
    '<div style="color:#aab5c2;margin-top:7px;font-size:13px;">'
    'Analisis Konsistensi Caption dan Gambar menggunakan '
    'IndoBERT dan ResNet-18'
    '</div>'
    '</div>'
)

st.markdown(
    footer_html,
    unsafe_allow_html=True
)