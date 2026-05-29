import streamlit as st
import pandas as pd
import numpy as np
import os
import hashlib
import requests
import re
import base64
import json
from datetime import datetime

# ── scikit-learn ──────────────────────────────────────────────────────────────
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ── geopy ─────────────────────────────────────────────────────────────────────
try:
    from geopy.geocoders import Nominatim
    GEOPY_OK = True
except ImportError:
    GEOPY_OK = False

# ── fpdf ──────────────────────────────────────────────────────────────────────
try:
    from fpdf import FPDF
    FPDF_OK = True
except ImportError:
    FPDF_OK = False

# ── plotly & seaborn (for advanced analytics) ────────────────────────────────
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_OK = True
except ImportError:
    PLOTLY_OK = False

try:
    import seaborn as sns
    import matplotlib.pyplot as plt
    MATPLOTLIB_OK = True
except ImportError:
    MATPLOTLIB_OK = False

# ═════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ═════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="GenAI Health - Genetic Disease AI",
    layout="wide",
    page_icon="🧬",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "GenAI Health System v3.2"
    }
)

# ═════════════════════════════════════════════════════════════════════════════
#  GLOBAL CSS (Enhanced Design with Advanced Effects)
# ═════════════════════════════════════════════════════════════════════════════
GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800;900&display=swap');

:root {
    --coral    : #FF6B6B;
    --coral-lt : #FFF0F0;
    --amber    : #FF9F43;
    --amber-lt : #FFF8EE;
    --teal     : #00C9A7;
    --teal-lt  : #E6FAF7;
    --sky      : #54A0FF;
    --sky-lt   : #EBF4FF;
    --violet   : #8B5CF6;
    --violet-lt: #F5F0FF;
    --rose     : #F472B6;
    --rose-lt  : #FDF2F8;
    --ink      : #0F172A;
    --ink2     : #334155;
    --muted    : #64748B;
    --border   : #E2E8F0;
    --bg       : #F8FAFC;
    --surface  : #FFFFFF;
    --radius   : 20px;
    --shadow   : 0 4px 20px rgba(15,23,42,.05);
    --shadow-md: 0 10px 40px rgba(15,23,42,.08);
    --shadow-lg: 0 20px 60px rgba(15,23,42,.12);
}

* { box-sizing: border-box; }

.stApp {
    background: transparent !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: var(--ink) !important;
}

/* ── ANIMATIONS ── */
@keyframes gradientMesh {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes fadeUp { 
    from { opacity: 0; transform: translateY(30px); } 
    to { opacity: 1; transform: translateY(0); } 
}
@keyframes slideIn { 
    from { opacity: 0; transform: translateX(-20px); } 
    to { opacity: 1; transform: translateX(0); } 
}
@keyframes popIn {
    0% { opacity: 0; transform: scale(0.9); }
    70% { opacity: 1; transform: scale(1.02); }
    100% { opacity: 1; transform: scale(1); }
}
@keyframes pulse { 
    0% { transform: scale(1); box-shadow: 0 0 0 0 rgba(255, 107, 107, 0.4); } 
    70% { transform: scale(1.05); box-shadow: 0 0 0 15px rgba(255, 107, 107, 0); } 
    100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(255, 107, 107, 0); } 
}
@keyframes float {
    0% { transform: translateY(0px); }
    50% { transform: translateY(-10px); }
    100% { transform: translateY(0px); }
}
@keyframes shimmer {
    0% { background-position: -200% center; }
    100% { background-position: 200% center; }
}
@keyframes scanline {
    0% { top: 0%; opacity: 0; }
    10% { opacity: 1; }
    90% { opacity: 1; }
    100% { top: 100%; opacity: 0; }
}

.fade-up { animation: fadeUp .6s cubic-bezier(0.16, 1, 0.3, 1) both; }
.slide-in { animation: slideIn .6s cubic-bezier(0.16, 1, 0.3, 1) both; }
.pop-in { animation: popIn .5s cubic-bezier(0.175, 0.885, 0.32, 1.275) both; }
.pulse   { animation: pulse 2.5s infinite; }
.float   { animation: float 4s ease-in-out infinite; }

/* ── DYNAMIC BACKGROUND ── */
.stApp::before {
    content: "";
    position: fixed;
    top: 0; left: 0; width: 100vw; height: 100vh;
    background: linear-gradient(-45deg, rgba(255,107,107,0.04), rgba(0,201,167,0.04), rgba(139,92,246,0.04), rgba(244,114,182,0.04));
    background-size: 400% 400%;
    animation: gradientMesh 15s ease infinite;
    pointer-events: none;
    z-index: -1;
}

/* Hide default Streamlit elements */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem !important; padding-bottom: 4rem !important; }

/* ── SIDEBAR ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%) !important;
    border-right: 1px solid rgba(255,255,255,0.05) !important;
}
section[data-testid="stSidebar"] * {
    transition: all 0.3s ease;
}
section[data-testid="stSidebar"] .stSelectbox label {
    color: #94A3B8 !important;
    font-size: .75rem !important;
    text-transform: uppercase !important;
    letter-spacing: .08em !important;
    font-weight: 700 !important;
}
section[data-testid="stSidebar"] .stSelectbox > div > div {
    background: rgba(255,255,255,.05) !important;
    border: 1px solid rgba(255,255,255,.1) !important;
    border-radius: 14px !important;
    color: white !important;
    backdrop-filter: blur(10px);
}
section[data-testid="stSidebar"] .stSelectbox > div > div:hover {
    border-color: rgba(255,255,255,.3) !important;
    background: rgba(255,255,255,.08) !important;
}
section[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] span {
    color: white !important;
    -webkit-text-fill-color: white !important;
    font-weight: 600;
}
section[data-testid="stSidebar"] .stSelectbox svg { fill: #94A3B8 !important; }

/* ── BUTTONS (Shimmer Effect) ── */
.stButton > button {
    background: linear-gradient(120deg, var(--coral) 0%, var(--amber) 50%, var(--coral) 100%) !important;
    background-size: 200% auto !important;
    color: #fff !important;
    border: none !important;
    border-radius: 14px !important;
    padding: .9rem 2rem !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 800 !important;
    letter-spacing: .02em !important;
    width: 100% !important;
    box-shadow: 0 8px 20px rgba(255,107,107,.3) !important;
    transition: transform .2s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow .2s ease !important;
    cursor: pointer !important;
}
.stButton > button:hover {
    transform: translateY(-4px) !important;
    box-shadow: 0 12px 25px rgba(255,107,107,.45) !important;
    animation: shimmer 2.5s linear infinite !important;
}
.stButton > button:active { transform: translateY(1px) !important; }

.stDownloadButton > button {
    background: linear-gradient(120deg, var(--teal) 0%, var(--sky) 50%, var(--teal) 100%) !important;
    background-size: 200% auto !important;
    color: #fff !important;
    border: none !important;
    border-radius: 14px !important;
    padding: .9rem 2rem !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 800 !important;
    width: 100% !important;
    box-shadow: 0 8px 20px rgba(0,201,167,.3) !important;
    transition: transform .2s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow .2s ease !important;
}
.stDownloadButton > button:hover {
    transform: translateY(-4px) !important;
    box-shadow: 0 12px 25px rgba(0,201,167,.45) !important;
    animation: shimmer 2.5s linear infinite !important;
}

/* ── INPUT FIELDS (Glow on Focus) ── */
.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stTextArea > div > div > textarea {
    background: var(--surface) !important;
    border: 2px solid var(--border) !important;
    border-radius: 14px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: .95rem !important;
    font-weight: 500 !important;
    color: var(--ink) !important;
    padding: .75rem 1.2rem !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    box-shadow: inset 0 2px 4px rgba(0,0,0,0.02) !important;
}
.stTextInput > div > div > input:focus,
.stNumberInput > div > div > input:focus {
    border-color: var(--coral) !important;
    background: #fff !important;
    box-shadow: 0 0 0 4px rgba(255,107,107,.15), inset 0 2px 4px rgba(0,0,0,0.01) !important;
    transform: translateY(-1px);
    outline: none !important;
}

/* ── LABELS WITH CSS TOOLTIPS ── */
.stTextInput > label,
.stNumberInput > label,
.stSelectbox > label,
.stTextArea > label,
.stMultiSelect > label,
.stSlider > label {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: .8rem !important;
    font-weight: 800 !important;
    color: var(--ink2) !important;
    letter-spacing: .04em !important;
    margin-bottom: 0.3rem !important;
}

label[data-testid="stMarkdownLabel"] {
    position: relative;
    cursor: help;
    display: inline-block;
}
label[data-testid="stMarkdownLabel"]::after {
    content: attr(data-tooltip);
    position: absolute;
    bottom: 130%;
    left: 50%;
    transform: translateX(-50%) translateY(10px);
    background: rgba(15, 23, 42, 0.95);
    backdrop-filter: blur(4px);
    color: white;
    font-size: 0.75rem;
    font-weight: 500;
    text-transform: none;
    letter-spacing: normal;
    padding: 6px 12px;
    border-radius: 8px;
    white-space: nowrap;
    z-index: 100;
    opacity: 0;
    visibility: hidden;
    transition: all 0.2s ease;
    box-shadow: 0 4px 15px rgba(0,0,0,0.15);
    pointer-events: none;
}
label[data-testid="stMarkdownLabel"]:hover::after {
    opacity: 1;
    visibility: visible;
    transform: translateX(-50%) translateY(0);
}

/* ── ENHANCED CARDS ── */
.hover-card {
    background: rgba(255, 255, 255, 0.8) !important;
    backdrop-filter: blur(12px) !important;
    transition: transform 0.3s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.3s ease, border-color 0.3s ease;
    border-radius: var(--radius);
    position: relative;
    overflow: hidden;
}
.hover-card:hover {
    transform: translateY(-6px) scale(1.01);
    box-shadow: var(--shadow-lg) !important;
}

/* ── KPI CARDS ── */
.kpi-card {
    transition: all 0.3s cubic-bezier(0.34, 1.56, 0.64, 1);
    border-radius: 20px;
    position: relative;
    overflow: hidden;
    z-index: 1;
}
.kpi-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: linear-gradient(135deg, rgba(255,255,255,0.4), rgba(255,255,255,0));
    z-index: -1;
}
.kpi-card:hover {
    transform: translateY(-8px) scale(1.02);
    box-shadow: var(--shadow-md);
}

/* ── PROGRESS BAR ── */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, var(--coral), var(--amber), var(--teal)) !important;
    background-size: 200% auto !important;
    animation: shimmer 3s linear infinite !important;
    border-radius: 99px !important;
}
.stProgress > div > div > div { border-radius: 99px !important; background: #E2E8F0 !important; height: 12px !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(100,116,139,0.3); border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: rgba(100,116,139,0.5); }

/* ── HEADINGS ── */
.gradient-underline {
    background: linear-gradient(90deg, var(--coral), var(--amber), var(--teal));
    height: 6px;
    width: 80px;
    border-radius: 99px;
    margin-top: 0.6rem;
    box-shadow: 0 2px 10px rgba(255,107,107,0.3);
}

/* Result Scanning Animation */
.scan-container {
    position: relative;
    overflow: hidden;
}
.scan-line {
    position: absolute;
    left: 0;
    width: 100%;
    height: 4px;
    background: rgba(255, 255, 255, 0.8);
    box-shadow: 0 0 20px 4px rgba(255,255,255,0.5);
    z-index: 10;
    animation: scanline 2.5s ease-in-out infinite;
}
</style>
"""
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
#  FILE CONSTANTS
# ═════════════════════════════════════════════════════════════════════════════
USERS_FILE    = "users.csv"
PATIENTS_FILE = "patients.csv"
DATASET_FILE  = "genetic_disease_dataset.csv"
PENDING_FILE  = "pending_users.csv"

# ═════════════════════════════════════════════════════════════════════════════
#  AUTH HELPERS
# ═════════════════════════════════════════════════════════════════════════════
def hash_pw(pw: str) -> str:
    if pd.isna(pw) or not isinstance(pw, str):
        pw = ""
    return hashlib.sha256(pw.encode("utf-8")).hexdigest()

def ensure_users_file():
    if not os.path.exists(USERS_FILE):
        pd.DataFrame(columns=["username", "password_hash"]).to_csv(USERS_FILE, index=False)

def ensure_pending_file():
    if not os.path.exists(PENDING_FILE):
        pd.DataFrame(columns=["username", "password_hash", "requested_at"]).to_csv(PENDING_FILE, index=False)

ensure_users_file()
ensure_pending_file()

def load_users() -> pd.DataFrame:
    df = pd.read_csv(USERS_FILE)
    if "password" in df.columns and "password_hash" not in df.columns:
        df["password"] = df["password"].fillna("").astype(str)
        df["password_hash"] = df["password"].apply(lambda x: hash_pw(x) if x else "")
        df.drop(columns=["password"], inplace=True, errors="ignore")
        df.to_csv(USERS_FILE, index=False)
    if "password_hash" not in df.columns:
        df["password_hash"] = ""
    df["password_hash"] = df["password_hash"].fillna("").astype(str)
    return df

def load_pending() -> pd.DataFrame:
    df = pd.read_csv(PENDING_FILE)
    for col in ["username", "password_hash", "requested_at"]:
        if col not in df.columns:
            df[col] = ""
    return df

def save_user(username: str, pw_hash: str):
    df = load_users()
    new_row = pd.DataFrame([[username, pw_hash]], columns=["username", "password_hash"])
    pd.concat([df, new_row], ignore_index=True).to_csv(USERS_FILE, index=False)

def save_pending(username: str, pw_hash: str):
    df = load_pending()
    new_row = pd.DataFrame([[username, pw_hash, datetime.now().strftime("%Y-%m-%d %H:%M:%S")]],
                           columns=["username", "password_hash", "requested_at"])
    pd.concat([df, new_row], ignore_index=True).to_csv(PENDING_FILE, index=False)

def approve_user(username: str):
    pending = load_pending()
    row = pending[pending["username"] == username]
    if row.empty:
        return False
    pw_hash = row.iloc[0]["password_hash"]
    save_user(username, pw_hash)
    pending = pending[pending["username"] != username]
    pending.to_csv(PENDING_FILE, index=False)
    return True

def reject_user(username: str):
    pending = load_pending()
    pending = pending[pending["username"] != username]
    pending.to_csv(PENDING_FILE, index=False)

def authenticate(username: str, password: str) -> bool:
    if username == "admin" and password == "admin123":
        return True
    df = load_users()
    pw_hash = hash_pw(password)
    mask = (df["username"] == username) & (df["password_hash"] == pw_hash)
    return bool(mask.any())

def is_admin(username: str) -> bool:
    return username == "admin"

# ═════════════════════════════════════════════════════════════════════════════
#  VALIDATION HELPERS
# ═════════════════════════════════════════════════════════════════════════════
def is_valid_email(email: str) -> bool:
    pattern = r'^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email.strip()))

def is_valid_phone(phone: str) -> bool:
    digits = re.sub(r'[\s\-\(\)\+]', '', phone)
    return digits.isdigit() and 7 <= len(digits) <= 15

# ═════════════════════════════════════════════════════════════════════════════
#  DISEASE LABEL MAP
# ═════════════════════════════════════════════════════════════════════════════
DISEASE_MAP = {
    0: "Thalassemia",
    1: "Hemophilia",
    2: "Breast Cancer",
    3: "Sickle Cell Anemia",
    4: "Cystic Fibrosis",
}

# ═════════════════════════════════════════════════════════════════════════════
#  MODEL TRAINING
# ═════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Booting AI Neural Network...")
def train_model():
    if not os.path.exists(DATASET_FILE):
        return None, None, None, None, 0.0, None

    data = pd.read_csv(DATASET_FILE)
    data.dropna(how="all", inplace=True)

    if "Disease" not in data.columns:
        return None, None, None, None, 0.0, None

    X = data.drop("Disease", axis=1).copy()
    y = data["Disease"].copy()

    for col in X.columns:
        if X[col].dtype == "object":
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

    X = X.fillna(X.median(numeric_only=True))
    d_enc = LabelEncoder()
    y_enc = d_enc.fit_transform(y.astype(str))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    sc = StandardScaler()
    X_train_sc = sc.fit_transform(X_train)
    X_test_sc  = sc.transform(X_test)

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train_sc, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test_sc))
    return clf, sc, d_enc, list(X.columns), acc, clf.feature_importances_

_clf, _scaler, _d_encoder, _feature_cols, _accuracy, _feature_importances = train_model()
MODEL_READY = _clf is not None

# ═════════════════════════════════════════════════════════════════════════════
#  PREDICTION HELPER
# ═════════════════════════════════════════════════════════════════════════════
def run_prediction(input_dict: dict):
    if not MODEL_READY:
        return "Model Unavailable", 0.0
    row    = {col: input_dict.get(col, 0) for col in _feature_cols}
    df     = pd.DataFrame([row])
    scaled = _scaler.transform(df)
    idx    = int(_clf.predict(scaled)[0])
    proba  = _clf.predict_proba(scaled)[0]
    risk   = float(max(proba)) * 100
    try:
        label = str(_d_encoder.inverse_transform([idx])[0])
        if label.isdigit():
            raise ValueError
    except Exception:
        label = DISEASE_MAP.get(idx, "Unknown Disease")
    return label, risk

# ═════════════════════════════════════════════════════════════════════════════
#  PATIENT RECORD
# ═════════════════════════════════════════════════════════════════════════════
def save_patient(name, age, gender, email, phone, disease, risk, features=None):
    rec = pd.DataFrame([{
        "Name"      : name,
        "Age"       : age,
        "Gender"    : gender,
        "Email"     : email,
        "Phone"     : phone,
        "Prediction": disease,
        "Risk"      : round(risk, 2),
        "Date"      : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Features"  : json.dumps(features) if features else ""
    }])
    if not os.path.exists(PATIENTS_FILE):
        rec.to_csv(PATIENTS_FILE, index=False)
    else:
        existing = pd.read_csv(PATIENTS_FILE)
        pd.concat([existing, rec], ignore_index=True).to_csv(PATIENTS_FILE, index=False)

# ═════════════════════════════════════════════════════════════════════════════
#  PDF REPORT (unchanged logic)
# ═════════════════════════════════════════════════════════════════════════════
def sanitize_text(text):
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    replacements = {
        '\u2014': '-', '\u2013': '-', '\u2018': "'", '\u2019': "'",
        '\u201c': '"', '\u201d': '"', '\u2026': '...', '\u2022': '*',
        '\u00b7': '*', '\u2192': '->', '\u2190': '<-', '\u2191': '^',
        '\u2193': 'v', '\u21d2': '=>', '\u00d7': 'x', '\u00f7': '/',
        '\u00b1': '+/-', '\u2264': '<=', '\u2265': '>=', '\u2260': '!=',
        '\u2248': '~=', '\u00b0': ' deg', '\u00a9': '(c)', '\u00ae': '(R)',
        '\u2122': '(TM)', '\u20ac': 'EUR', '\u00a3': 'GBP', '\u00a5': 'JPY',
        '\u20b9': 'INR', '\u00a2': 'c', '\u03b1': 'alpha', '\u03b2': 'beta',
        '\u03b3': 'gamma', '\u03b4': 'delta', '\u03bc': 'mu', '\u03c0': 'pi',
        '\u03c3': 'sigma', '\u200b': '', '\u200c': '', '\u200d': '',
        '\ufeff': '', '\u00a0': ' ', '\n': ' ', '\r': '', '\t': '    ',
    }
    for uc, ac in replacements.items():
        text = text.replace(uc, ac)
    text = text.encode('ascii', 'ignore').decode('ascii')
    return text.strip()

def generate_pdf(patient: dict, disease: str, risk: float, params: dict) -> bytes:
    if not FPDF_OK:
        return b""
    try:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        disease = sanitize_text(disease)
        patient_clean = {sanitize_text(str(k)): sanitize_text(str(v)) for k, v in patient.items()}
        params_clean  = {sanitize_text(str(k)): v for k, v in params.items()}

        pdf.set_fill_color(255, 107, 107)
        pdf.rect(0, 0, 210, 32, "F")
        pdf.set_font("Arial", "B", 20)
        pdf.set_text_color(255, 255, 255)
        pdf.set_xy(10, 8)
        pdf.cell(0, 10, "GenAI Health", 0, 1, "L")
        pdf.set_font("Arial", "", 11)
        pdf.set_xy(10, 18)
        pdf.cell(0, 8, "AI-Powered Genetic Disease Screening Report", 0, 1, "L")
        pdf.set_font("Arial", "", 9)
        pdf.set_xy(10, 8)
        pdf.cell(0, 10, datetime.now().strftime("%d %B %Y"), 0, 0, "R")
        pdf.ln(20)

        pdf.set_text_color(40, 40, 40)
        pdf.set_font("Arial", "B", 14)
        pdf.set_fill_color(255, 240, 240)
        pdf.cell(0, 10, "  Patient Information", 0, 1, "L", True)
        pdf.ln(2)
        for key, value in patient_clean.items():
            pdf.set_font("Arial", "B", 10)
            pdf.set_text_color(100, 100, 100)
            pdf.cell(50, 8, str(key) + ":", 0, 0, "L")
            pdf.set_font("Arial", "", 10)
            pdf.set_text_color(40, 40, 40)
            pdf.cell(0, 8, str(value), 0, 1, "L")
        pdf.ln(5)

        pdf.set_font("Arial", "B", 14)
        pdf.set_fill_color(220, 255, 245)
        pdf.cell(0, 10, "  Prediction Results", 0, 1, "L", True)
        pdf.ln(2)

        if risk > 70:
            risk_cat   = "HIGH RISK"
            risk_color = (255, 80, 80)
        elif risk > 40:
            risk_cat   = "MODERATE RISK"
            risk_color = (255, 159, 67)
        else:
            risk_cat   = "LOW RISK"
            risk_color = (0, 201, 167)

        pdf.set_font("Arial", "B", 10); pdf.set_text_color(100, 100, 100)
        pdf.cell(50, 8, "Predicted Disease:", 0, 0, "L")
        pdf.set_font("Arial", "B", 12); pdf.set_text_color(40, 40, 40)
        pdf.cell(0, 8, disease, 0, 1, "L")

        pdf.set_font("Arial", "B", 10); pdf.set_text_color(100, 100, 100)
        pdf.cell(50, 8, "Risk Score:", 0, 0, "L")
        pdf.set_font("Arial", "B", 14); pdf.set_text_color(*risk_color)
        pdf.cell(0, 8, f"{risk:.1f}%", 0, 1, "L")

        pdf.set_font("Arial", "B", 10); pdf.set_text_color(100, 100, 100)
        pdf.cell(50, 8, "Risk Category:", 0, 0, "L")
        pdf.set_font("Arial", "B", 11); pdf.set_text_color(*risk_color)
        pdf.cell(0, 8, risk_cat, 0, 1, "L")
        pdf.ln(5)

        pdf.set_text_color(40, 40, 40)
        pdf.set_font("Arial", "B", 14)
        pdf.set_fill_color(235, 240, 255)
        pdf.cell(0, 10, "  Laboratory Parameters", 0, 1, "L", True)
        pdf.ln(2)
        for key, value in list(params_clean.items())[:14]:
            val_str = f"{value:.4f}" if isinstance(value, float) else sanitize_text(str(value))
            pdf.set_font("Arial", "B", 9); pdf.set_text_color(100, 100, 100)
            pdf.cell(45, 7, sanitize_text(str(key)) + ":", 0, 0, "L")
            pdf.set_font("Arial", "", 9); pdf.set_text_color(40, 40, 40)
            pdf.cell(45, 7, val_str, 0, 1, "L")
        pdf.ln(5)

        pdf.set_text_color(40, 40, 40)
        pdf.set_font("Arial", "B", 14)
        pdf.set_fill_color(255, 248, 238)
        pdf.cell(0, 10, "  Recommendations", 0, 1, "L", True)
        pdf.ln(2)

        if risk > 70:
            rec_title      = "URGENT ACTION REQUIRED"
            recommendation = (
                "Your screening indicates a HIGH RISK for the predicted condition. "
                "We strongly recommend immediate consultation with a genetic specialist or counselor. "
                "Please schedule an appointment with your healthcare provider as soon as possible "
                "to discuss confirmatory testing and potential treatment options. "
                "Early intervention can significantly improve outcomes."
            )
        elif risk > 40:
            rec_title      = "FOLLOW-UP RECOMMENDED"
            recommendation = (
                "Your screening indicates a MODERATE RISK for the predicted condition. "
                "We recommend scheduling a follow-up appointment with your healthcare provider "
                "to discuss additional confirmatory genetic testing. "
                "Further evaluation is advisable to better understand your risk profile."
            )
        else:
            rec_title      = "ROUTINE MONITORING"
            recommendation = (
                "Your screening indicates a LOW RISK for the predicted condition. "
                "No immediate action is required. Continue with routine health check-ups "
                "and maintain a healthy lifestyle. Regular screening as recommended by "
                "your healthcare provider is advised."
            )

        pdf.set_font("Arial", "B", 10); pdf.set_text_color(*risk_color)
        pdf.cell(0, 7, rec_title, 0, 1, "L")
        pdf.set_font("Arial", "", 10); pdf.set_text_color(60, 60, 60)
        pdf.multi_cell(0, 5, sanitize_text(recommendation))

        pdf.set_y(-35)
        pdf.set_draw_color(200, 200, 200)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(3)
        pdf.set_font("Arial", "B", 8); pdf.set_text_color(150, 150, 150)
        pdf.cell(0, 4, "IMPORTANT DISCLAIMER", 0, 1, "C")
        pdf.set_font("Arial", "I", 7); pdf.set_text_color(130, 130, 130)
        pdf.multi_cell(0, 3, sanitize_text(
            "This report is generated by an AI-powered screening tool and is intended for "
            "informational purposes only. It does not constitute a medical diagnosis. "
            "All results must be reviewed and confirmed by a qualified healthcare professional "
            "before any clinical decisions are made."
        ), align="C")
        pdf.ln(2)
        pdf.set_font("Arial", "", 7)
        pdf.cell(0, 4,
            f"GenAI Health System v3.2  |  Report ID: {datetime.now().strftime('%Y%m%d%H%M%S')}  |   "
            f"Generated: {datetime.now().strftime('%d %b %Y %H:%M:%S')}",
            0, 0, "C")

        return bytes(pdf.output(dest="S"))
    except Exception as e:
        st.error(f"PDF generation error: {e}")
        return b""

# ═════════════════════════════════════════════════════════════════════════════
#  UI HELPERS (Enhanced with Slide-in and Pop effects)
# ═════════════════════════════════════════════════════════════════════════════
def page_heading(title: str, subtitle: str = "", accent: str = "#FF6B6B"):
    st.markdown(f"""
    <div style="margin-bottom:2.5rem;" class="slide-in">
        <h1 style="font-family:'Plus Jakarta Sans',sans-serif;font-size:2.8rem;
                   font-weight:900;color:#0F172A;line-height:1.2;margin-bottom:.3rem;
                   letter-spacing:-0.03em;">
            {title}
        </h1>
        {"<p style='color:#64748B;font-size:1.1rem;font-weight:500;line-height:1.6;margin:0;'>" + subtitle + "</p>" if subtitle else ""}
        <div class="gradient-underline"></div>
    </div>
    """, unsafe_allow_html=True)

def card_open(title: str, icon: str, accent: str):
    st.markdown(f"""
    <div class="hover-card slide-in" style="background:#fff;border-radius:24px;padding:2rem 2rem 0.5rem;
                box-shadow:var(--shadow);border-left:8px solid {accent};margin-bottom:1.5rem;">
        <h3 style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.1rem;
                   font-weight:800;color:#0F172A;margin-bottom:1.5rem;display:flex;align-items:center;gap:0.6rem;">
            <span style="font-size:1.5rem;" class="pulse">{icon}</span> {title}
        </h3>
    """, unsafe_allow_html=True)

def card_close():
    st.markdown("</div>", unsafe_allow_html=True)

def kpi_card(icon: str, label: str, value: str, accent: str, bg: str):
    st.markdown(f"""
    <div class="kpi-card fade-up" style="background:{bg};border-radius:24px;padding:1.6rem 1rem;
                text-align:center;border:1px solid {accent}40;
                box-shadow:0 8px 24px {accent}20;margin-bottom:1rem;">
        <div style="font-size:2.5rem;margin-bottom:.5rem;text-shadow: 0 4px 10px {accent}40;" class="float">{icon}</div>
        <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:2.2rem;
                    font-weight:900;color:{accent};line-height:1;">{value}</div>
        <div style="color:#475569;font-size:.8rem;font-weight:700;margin-top:.5rem;
                    text-transform:uppercase;letter-spacing:.08em;">{label}</div>
    </div>
    """, unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
#  SESSION STATE
# ═════════════════════════════════════════════════════════════════════════════
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""

# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: HOME
# ═════════════════════════════════════════════════════════════════════════════
def page_home():
    st.markdown("""
    <div class="pop-in hover-card" style="
        background:linear-gradient(135deg, #FFF5F5 0%, #FFFBF2 45%, #F0FFFE 100%);
        border-radius:36px;padding:4rem 3.5rem;margin-bottom:3rem;
        border:1px solid rgba(255,107,107,0.3);position:relative;overflow:hidden;
        box-shadow: 0 20px 60px rgba(255,107,107,0.15);">
        <div style="position:absolute;top:-20%;right:-10%;width:400px;height:400px;
                    background:radial-gradient(circle, rgba(255,107,107,0.1) 0%, transparent 70%);
                    border-radius:50%;pointer-events:none;animation: pulse 6s infinite;"></div>
        <div style="display:flex;flex-wrap:wrap;gap:.8rem;margin-bottom:1.5rem;">
            <span style="background:linear-gradient(135deg,#FF6B6B,#FF9F43);color:#fff;
                         padding:.4rem 1rem;border-radius:99px;font-size:.8rem;font-weight:800;
                         box-shadow: 0 4px 10px rgba(255,107,107,0.3);">AI-POWERED</span>
            <span style="background:linear-gradient(135deg,#00C9A7,#54A0FF);color:#fff;
                         padding:.4rem 1rem;border-radius:99px;font-size:.8rem;font-weight:800;
                         box-shadow: 0 4px 10px rgba(0,201,167,0.3);">95%+ ACCURACY</span>
            <span style="background:linear-gradient(135deg,#8B5CF6,#F472B6);color:#fff;
                         padding:.4rem 1rem;border-radius:99px;font-size:.8rem;font-weight:800;
                         box-shadow: 0 4px 10px rgba(139,92,246,0.3);">SECURE</span>
        </div>
        <h1 style="font-family:'Plus Jakarta Sans',sans-serif;font-size:3.8rem;font-weight:900;
                   line-height:1.15;color:#0F172A;max-width:700px;margin-bottom:1.2rem;
                   background:linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
                   -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                   letter-spacing:-0.03em;">
            Predict Genetic Disorders<br>
            <span style="background:linear-gradient(135deg,#FF6B6B 0%,#FF9F43 100%);
                         -webkit-background-clip:text;-webkit-text-fill-color:transparent;">with AI Precision</span>
        </h1>
        <p style="color:#475569;font-size:1.15rem;max-width:600px;line-height:1.75;margin:0;font-weight:500;">
            Leverage clinical-grade machine learning to screen for five major genetic diseases.
            Get instant risk scores, downloadable PDF reports, and locate nearby specialists — all in one platform.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""<h2 class="slide-in" style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.8rem;
        font-weight:900;color:#0F172A;margin-bottom:1.5rem;letter-spacing:-0.02em;">Diseases We Screen</h2>""",
        unsafe_allow_html=True)

    diseases = [
        ("🩸", "Thalassemia",     "Inherited Hb synthesis disorder",  "#FF6B6B", "#FFF5F5"),
        ("💉", "Hemophilia",      "Clotting factor deficiency",       "#FF9F43", "#FFF8EE"),
        ("🎗️","Breast Cancer",   "BRCA1/BRCA2 mutation risk",        "#F472B6", "#FDF2F8"),
        ("🔴", "Sickle Cell",     "RBC morphology vascular disorder", "#8B5CF6", "#F5F0FF"),
        ("🫁", "Cystic Fibrosis", "CFTR gene mucus build-up",         "#00C9A7", "#E6FAF7"),
    ]
    d_cols = st.columns(5)
    for col, (emoji, name, desc, accent, bg) in zip(d_cols, diseases):
        with col:
            st.markdown(f"""
            <div class="hover-card fade-up" style="background:{bg};border-radius:24px;padding:2rem 1.2rem;
                        text-align:center;border:2px solid {accent}30;transition:all 0.3s;
                        box-shadow: 0 10px 30px {accent}15;">
                <div style="font-size:3rem;margin-bottom:.8rem;text-shadow: 0 5px 15px {accent}40;" class="float">{emoji}</div>
                <h4 style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:900;
                           font-size:1.05rem;color:#0F172A;margin:0 0 .5rem;">{name}</h4>
                <p style="color:#475569;font-size:.8rem;font-weight:500;line-height:1.5;margin:0 0 1rem;">{desc}</p>
                <div style="display:inline-block;background:{accent};color:#fff;
                            padding:.3rem 1rem;border-radius:99px;font-size:.7rem;font-weight:800;
                            box-shadow: 0 4px 10px {accent}40;">Detectable</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:3rem'></div>", unsafe_allow_html=True)
    features = [
        ("🎯", "Clinical Accuracy",   "Random Forest trained on thousands of genetic markers",    "#FF6B6B"),
        ("⚡", "Instant Results",     "Sub-second disease risk scores with confidence levels",    "#FF9F43"),
        ("📄", "Downloadable Reports", "Generate and download comprehensive PDF medical reports instantly", "#00C9A7"),
        ("🗺️","Specialist Locator",  "Find hospitals & clinics near any global location",          "#54A0FF"),
        ("📊", "Admin Dashboard",     "Real-time charts and patient management for admins only",   "#8B5CF6"),
        ("🔒", "Secure & Private",    "Admin-approved accounts, hashed credentials",                "#F472B6"),
    ]
    st.markdown("""<h2 class="slide-in" style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.8rem;
        font-weight:900;color:#0F172A;margin-bottom:1.5rem;letter-spacing:-0.02em;">Platform Capabilities</h2>""",
        unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    for i, (col, (icon, title, desc, accent)) in enumerate(zip([f1,f2,f3,f1,f2,f3], features)):
        with col:
            st.markdown(f"""
            <div class="hover-card fade-up" style="background:#fff;border-radius:24px;padding:1.6rem 1.4rem;
                        border-left:6px solid {accent};box-shadow:var(--shadow-md);margin-bottom:1.2rem;
                        animation-delay: {i * 0.1}s;">
                <div style="font-size:2.2rem;margin-bottom:.8rem;text-shadow: 0 4px 12px {accent}40;">{icon}</div>
                <h4 style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:900;
                           font-size:1.05rem;color:#0F172A;margin:0 0 .4rem;">{title}</h4>
                <p style="color:#475569;font-size:.88rem;font-weight:500;line-height:1.6;margin:0;">{desc}</p>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:2.5rem'></div>", unsafe_allow_html=True)
    acc_disp = f"{_accuracy*100:.1f}%" if MODEL_READY else "N/A"
    st.markdown("""<h2 class="slide-in" style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.8rem;
        font-weight:900;color:#0F172A;margin-bottom:1.5rem;letter-spacing:-0.02em;">Impact Numbers</h2>""",
        unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)
    with s1: kpi_card("👥","Patients Analyzed","10,000+","#FF6B6B","#FFF5F5")
    with s2: kpi_card("🎯","Model Accuracy",  acc_disp,  "#FF9F43","#FFF8EE")
    with s3: kpi_card("⚡","Prediction Time", "< 1 sec", "#00C9A7","#E6FAF7")
    with s4: kpi_card("🌍","Cities Covered",  "50+",     "#8B5CF6","#F5F0FF")

# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: LOGIN
# ═════════════════════════════════════════════════════════════════════════════
def page_login():
    page_heading("Welcome Back", "Sign in to access your personalised dashboard")
    _, c2, _ = st.columns([1, 1.4, 1])
    with c2:
        st.markdown("""
        <div class="hover-card pop-in" style="background:#fff;border-radius:32px;padding:3.5rem 2.5rem;
                    box-shadow: 0 20px 60px rgba(15,23,42,.1);border:1px solid rgba(15,23,42,.05);">
            <div style="text-align:center;font-size:4rem;margin-bottom:1rem;" class="float">🔐</div>
            <h3 style="text-align:center;font-family:'Plus Jakarta Sans',sans-serif;font-size:2rem;
                       font-weight:900;color:#0F172A;margin-bottom:2rem;">Sign In</h3>
        """, unsafe_allow_html=True)

        username = st.text_input("Username", placeholder="Enter your username", key="li_user")
        password = st.text_input("Password", type="password", placeholder="Enter your password", key="li_pass")
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        if st.button("Login Securely", use_container_width=True, key="li_btn"):
            if not username.strip() or not password:
                st.warning("Please fill in all fields.")
            elif authenticate(username.strip(), password):
                st.session_state.logged_in = True
                st.session_state.username  = username.strip()
                st.success(f"Welcome back, **{username}**!")
                st.rerun()
            else:
                pending = load_pending()
                if username.strip() in pending["username"].values:
                    st.warning("Your account is pending admin approval. Please wait for approval before logging in.")
                else:
                    st.error("Invalid username or password.")

        st.markdown("""
        <p style="text-align:center;color:#64748B;font-size:.85rem;margin-top:1.5rem;font-weight:500;">
            Default admin: <b style="color:#0F172A;">admin</b> / <b style="color:#0F172A;">admin123</b>
        </p></div>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: REGISTER
# ═════════════════════════════════════════════════════════════════════════════
def page_register():
    page_heading("Create Account", "Request access — the admin will review and approve your account")
    _, c2, _ = st.columns([1, 1.4, 1])
    with c2:
        st.markdown("""
        <div class="hover-card pop-in" style="background:#fff;border-radius:32px;padding:3.5rem 2.5rem;
                    box-shadow: 0 20px 60px rgba(15,23,42,.1);border:1px solid rgba(15,23,42,.05);">
            <div style="text-align:center;font-size:4rem;margin-bottom:1rem;" class="float">🧬</div>
            <h3 style="text-align:center;font-family:'Plus Jakarta Sans',sans-serif;font-size:2rem;
                       font-weight:900;color:#0F172A;margin-bottom:.5rem;">New Account</h3>
            <p style="text-align:center;color:#64748B;font-size:.9rem;font-weight:500;margin-bottom:2rem;">
                Your registration will be reviewed by the admin before activation.
            </p>
        """, unsafe_allow_html=True)

        username  = st.text_input("Username",         placeholder="Choose a username",    key="reg_user")
        password  = st.text_input("Password",         type="password", placeholder="Min 6 characters", key="reg_pass")
        password2 = st.text_input("Confirm Password", type="password", placeholder="Repeat your password", key="reg_pass2")
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        if st.button("Request Account", use_container_width=True, key="reg_btn"):
            users   = load_users()
            pending = load_pending()
            if not username.strip() or not password:
                st.warning("Please fill in all fields.")
            elif len(username.strip()) < 3:
                st.error("Username must be at least 3 characters.")
            elif len(password) < 6:
                st.error("Password must be at least 6 characters.")
            elif password != password2:
                st.error("Passwords do not match.")
            elif username.strip() in users["username"].values:
                st.error("That username is already taken.")
            elif username.strip() in pending["username"].values:
                st.warning("A registration request for this username already exists. Please wait for admin approval.")
            else:
                save_pending(username.strip(), hash_pw(password))
                st.success("Registration request submitted! The admin will review and approve your account shortly.")
                st.balloons()

        st.markdown("""
        <div style="margin-top:1.5rem;background:#FFF8EE;border-radius:16px;padding:1.2rem;
                    border:1px solid #FF9F4340;box-shadow:0 4px 15px rgba(255,159,67,.1);">
            <p style="color:#92400E;font-size:.85rem;margin:0;line-height:1.6;font-weight:600;">
                ⏳ <strong style="color:#b45309;">Pending Approval:</strong> After submitting, your account will be active
                once the administrator approves it. You will then be able to log in.
            </p>
        </div>
        </div>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: PREDICT (CORRECTED - CFTR_Mutation removed)
# ═════════════════════════════════════════════════════════════════════════════
def page_predict():
    page_heading("Disease Prediction",
                 "Enter clinical parameters to generate an AI-powered genetic risk assessment")

    if not MODEL_READY:
        st.error(f"AI model not ready. Ensure **{DATASET_FILE}** exists in the working directory.")
        return

    # Row 1
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        card_open("Patient Information", "👤", "#FF6B6B")
        name   = st.text_input("Full Name", placeholder="Patient's full legal name", key="p_name")
        age    = st.number_input("Age (years)", min_value=0, max_value=120, value=35, step=1, key="p_age")
        gender = st.selectbox("Biological Sex", ["Male", "Female"], key="p_gender")
        fam_hx = st.selectbox("Family History of Genetic Disease", ["No", "Yes"], key="p_fam")
        card_close()

    with r1c2:
        card_open("Blood Count Parameters", "🩸", "#FF9F43")
        st.markdown('<label data-tooltip="Normal range: 13.5-17.5 g/dL (men), 12.0-15.5 g/dL (women)">Hemoglobin (g/dL)</label>', unsafe_allow_html=True)
        hemoglobin       = st.number_input("Hemoglobin (g/dL)",      0.0, 25.0,   12.5, 0.1, key="p_hb", label_visibility="collapsed")
        st.markdown('<label data-tooltip="Elevated in thalassemia and some hemoglobinopathies">Fetal Hemoglobin (%)</label>', unsafe_allow_html=True)
        fetal_hemoglobin = st.number_input("Fetal Hemoglobin (%)",   0.0, 100.0,  1.0,  0.1, key="p_fhb", label_visibility="collapsed")
        st.markdown('<label data-tooltip="Red cell distribution width; high values suggest anemia">RDW-CV (%)</label>', unsafe_allow_html=True)
        rdw_cv           = st.number_input("RDW-CV (%)",             0.0, 40.0,   13.5, 0.1, key="p_rdw", label_visibility="collapsed")
        st.markdown('<label data-tooltip="Iron storage marker; low in iron deficiency, high in inflammation">Serum Ferritin (ng/mL)</label>', unsafe_allow_html=True)
        serum_ferritin   = st.number_input("Serum Ferritin (ng/mL)", 0.0, 5000.0, 100.0, 1.0, key="p_fer", label_visibility="collapsed")
        card_close()

    # Row 2 – Genetic Markers & Specialised Tests (CFTR removed)
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        card_open("Genetic Markers", "🔬", "#8B5CF6")
        st.markdown('<label data-tooltip="Overexpression may indicate breast/ovarian cancer risk">BRCA1 Expression Level</label>', unsafe_allow_html=True)
        brca1_expr = st.number_input("BRCA1 Expression Level",  0.0, 20.0, 1.0, 0.1, key="p_brca", label_visibility="collapsed")
        st.markdown('<label data-tooltip="Tumor suppressor gene; mutation often associated with cancer">p53 Mutation Detected</label>', unsafe_allow_html=True)
        p53_mut    = st.selectbox("p53 Mutation Detected",  ["No", "Yes"], key="p_p53", label_visibility="collapsed")
        card_close()

    with r2c2:
        card_open("Specialised Tests", "🧪", "#00C9A7")
        st.markdown('<label data-tooltip=">60 mEq/L is diagnostic for cystic fibrosis">Sweat Chloride (mEq/L)</label>', unsafe_allow_html=True)
        sweat_chloride = st.number_input("Sweat Chloride (mEq/L)",  0.0, 200.0, 30.0, 0.1, key="p_sweat", label_visibility="collapsed")
        st.markdown('<label data-tooltip="Sickle cell anemia patients show >50% sickled cells under hypoxia">Sickled RBC Percent (%)</label>', unsafe_allow_html=True)
        sickled_rbc    = st.number_input("Sickled RBC Percent (%)", 0.0, 100.0, 0.0,  0.1, key="p_rbc", label_visibility="collapsed")
        st.markdown('<label data-tooltip="Inflammatory marker; elevated in many genetic disorders">IL-6 Level (pg/mL)</label>', unsafe_allow_html=True)
        il6_level      = st.number_input("IL-6 Level (pg/mL)",      0.0, 500.0, 2.0,  0.1, key="p_il6", label_visibility="collapsed")
        card_close()

    # Contact details
    st.markdown("""
    <div class="hover-card slide-in" style="background:linear-gradient(135deg,#EBF4FF,#F0FFFE);
                border-radius:24px;padding:2rem;
                box-shadow:var(--shadow-md);border-left:8px solid #54A0FF;margin-bottom:1.5rem;">
        <h3 style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.1rem;
                   font-weight:900;color:#0F172A;margin-bottom:.5rem;">
            📬 Patient Contact Details
        </h3>
        <p style="color:#475569;font-size:.9rem;font-weight:500;margin:0 0 1.5rem;line-height:1.6;">
            Provide optional contact information to be included on the patient's generated medical record.
        </p>
    """, unsafe_allow_html=True)

    cc1, cc2 = st.columns(2)
    with cc1:
        patient_email = st.text_input("Email Address", placeholder="patient@example.com", key="p_email")
    with cc2:
        patient_phone = st.text_input("Phone Number", placeholder="+91 98765 43210", key="p_phone")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    predict_clicked = st.button("Run AI Prediction Analysis", use_container_width=True, key="pred_btn")

    if predict_clicked:
        errors = []
        if not name.strip():
            errors.append("Patient full name is required.")
        if patient_email.strip() and not is_valid_email(patient_email.strip()):
            errors.append("Please enter a valid email address (e.g. user@example.com).")
        if patient_phone.strip() and not is_valid_phone(patient_phone.strip()):
            errors.append("Please enter a valid phone number (7–15 digits).")
        if errors:
            for err in errors:
                st.warning(err)
            return

        # Input dictionary now matches training features exactly (no CFTR_Mutation)
        input_features = {
            "Age"                : int(age),
            "Gender"             : 1 if gender == "Male" else 0,
            "Family_History"     : 1 if fam_hx == "Yes" else 0,
            "Hemoglobin"         : hemoglobin,
            "Fetal_Hemoglobin"   : fetal_hemoglobin,
            "RDW_CV"             : rdw_cv,
            "Serum_Ferritin"     : serum_ferritin,
            "BRCA1_Expression"   : brca1_expr,
            "p53_Mutation"       : 1 if p53_mut == "Yes" else 0,
            "Sweat_Chloride"     : sweat_chloride,
            "Sickled_RBC_Percent": sickled_rbc,
            "IL6_Level"          : il6_level,
        }

        with st.spinner("Neural Network processing genetic markers..."):
            disease, risk = run_prediction(input_features)

        r_color = "#FF6B6B" if risk > 70 else "#FF9F43" if risk > 40 else "#00C9A7"
        r_bg    = "#FFF5F5" if risk > 70 else "#FFF8EE" if risk > 40 else "#E6FAF7"
        r_label = "HIGH RISK" if risk > 70 else "MODERATE RISK" if risk > 40 else "LOW RISK"
        r_icon  = "🔴" if risk > 70 else "🟡" if risk > 40 else "🟢"

        contact_parts = []
        if patient_email.strip(): contact_parts.append("Email: " + patient_email.strip())
        if patient_phone.strip(): contact_parts.append("Phone: " + patient_phone.strip())
        contact_badge = (
            '<div style="margin-top:1.5rem;background:rgba(255,255,255,.9);box-shadow: 0 4px 10px rgba(0,0,0,0.05);'
            'border-radius:12px;padding:.8rem 1.2rem;display:inline-block;">'
            '<span style="color:#475569;font-size:.85rem;font-weight:700;">'
            + " | ".join(contact_parts) + "</span></div>"
        ) if contact_parts else ""

        result_html = (
            '<div class="pop-in hover-card scan-container" style="background:' + r_bg + ';border-radius:32px;padding:3.5rem 2rem;'
            'text-align:center;border:3px solid ' + r_color + '40;margin:2rem 0;box-shadow: 0 20px 50px ' + r_color + '20;">'
            '<div class="scan-line"></div>'
            '<div style="font-size:4.5rem;margin-bottom:1rem;text-shadow: 0 10px 20px ' + r_color + '40;" class="pulse">🧬</div>'
            '<div style="background:' + r_color + ';color:#fff;display:inline-block;'
            'padding:.4rem 1.4rem;border-radius:99px;font-size:.85rem;font-weight:900;'
            'letter-spacing:.1em;margin-bottom:1.2rem;box-shadow: 0 5px 15px ' + r_color + '50;">' + r_icon + " " + r_label + "</div>"
            '<h2 style="font-family:\'Plus Jakarta Sans\',sans-serif;font-size:2.8rem;'
            'font-weight:900;color:#0F172A;margin-bottom:.5rem;letter-spacing:-0.03em;">' + disease + "</h2>"
            '<div style="font-size:4.5rem;font-weight:900;color:' + r_color + ';'
            'font-family:\'Plus Jakarta Sans\',sans-serif;line-height:1;text-shadow: 0 4px 12px ' + r_color + '30;">' + f"{risk:.1f}%" + "</div>"
            '<p style="color:#475569;margin-top:1rem;font-size:1.1rem;font-weight:600;">Predicted disease risk probability</p>'
            + contact_badge + "</div>"
        )
        st.markdown(result_html, unsafe_allow_html=True)
        st.progress(min(int(risk), 100))

        if risk > 70:
            st.error("**High Risk Detected** — Immediate specialist consultation strongly advised.")
        elif risk > 40:
            st.warning("**Moderate Risk Detected** — Further confirmatory genetic testing recommended.")
        else:
            st.success("**Low Risk** — Continue routine health monitoring.")

        # Save patient with features for trend analysis
        save_patient(
            name.strip(), int(age), gender,
            patient_email.strip() if patient_email.strip() else "N/A",
            patient_phone.strip() if patient_phone.strip() else "N/A",
            disease, risk, input_features
        )

        # Simulate email/SMS (placeholder)
        st.info("📧 Simulated email & SMS report sent to patient (feature placeholder).")

        # ── PDF ───────────────────────────────────────────────────────────
        if FPDF_OK:
            patient_info = {"Name": name.strip(), "Age": age, "Gender": gender, "Family History": fam_hx}
            if patient_email.strip(): patient_info["Email"] = patient_email.strip()
            if patient_phone.strip(): patient_info["Phone"] = patient_phone.strip()

            pdf_bytes = generate_pdf(patient_info, disease, risk, input_features)
            fn = f"GenAI_Report_{name.strip().replace(' ','_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

            if pdf_bytes:
                st.markdown("""
                <div class="hover-card pop-in" style="background:#fff;border-radius:24px;padding:2rem;
                            box-shadow:var(--shadow-md);border-left:8px solid #00C9A7;margin:1.5rem 0;">
                    <h3 style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.1rem;
                               font-weight:900;color:#0F172A;margin-bottom:.5rem;">📄 Download Official Report</h3>
                    <p style="color:#475569;font-size:.9rem;font-weight:500;margin:0 0 1.2rem;">
                        Securely download the clinical PDF report for your records.
                    </p>
                </div>
                """, unsafe_allow_html=True)

                st.download_button(
                    label="⬇️  Download Full Medical Report (PDF)",
                    data=pdf_bytes,
                    file_name=fn,
                    mime="application/pdf",
                    use_container_width=True,
                    key="dl_pdf"
                )
        else:
            st.info("Install **fpdf2** (`pip install fpdf2`) to enable PDF generation.")

# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: ADMIN DASHBOARD 
# ═════════════════════════════════════════════════════════════════════════════
def page_dashboard():
    page_heading("Admin Dashboard", "Patient analytics, prediction history & user management")

    # ── User approval panel ───────────────────────────────────────────────
    pending = load_pending()
    pending_count = len(pending)

    if pending_count > 0:
        st.markdown(f"""
        <div class="hover-card slide-in" style="background:linear-gradient(135deg,#FFF8EE,#FFF0F0);border-radius:24px;
                    padding:2rem;box-shadow:var(--shadow-md);border-left:8px solid #FF9F43;margin-bottom:2rem;">
            <h3 style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:900;
                       color:#0F172A;font-size:1.2rem;margin-bottom:.6rem;">
                ⏳ Pending User Approvals ({pending_count})
            </h3>
            <p style="color:#475569;font-size:.9rem;font-weight:500;margin:0;">
                Review and approve or reject new user registration requests below.
            </p>
        </div>
        """, unsafe_allow_html=True)

        for _, row in pending.iterrows():
            uname   = row["username"]
            req_at  = row.get("requested_at", "Unknown")
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                st.markdown(f"""
                <div class="fade-up" style="background:#fff;border-radius:16px;padding:1.2rem 1.5rem;
                            border:1px solid #E2E8F0;box-shadow: 0 4px 10px rgba(15,23,42,.03);">
                    <strong style="color:#0F172A;font-size:1.1rem;">{uname}</strong>
                    <span style="color:#94A3B8;font-size:.85rem;font-weight:600;margin-left:1rem;">Requested: {req_at}</span>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                if st.button("✅ Approve", key=f"approve_{uname}", use_container_width=True):
                    approve_user(uname)
                    st.success(f"**{uname}** has been approved and can now log in.")
                    st.rerun()
            with col3:
                if st.button("❌ Reject", key=f"reject_{uname}", use_container_width=True):
                    reject_user(uname)
                    st.warning(f"**{uname}** registration rejected.")
                    st.rerun()

        st.markdown("<hr style='border:none;border-top:2px dashed #E2E8F0;margin:2rem 0;'>", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="slide-in" style="background:#E6FAF7;border-radius:20px;padding:1.5rem 2rem;
                    border:2px solid #00C9A740;margin-bottom:2rem;box-shadow:0 4px 15px rgba(0,201,167,.1);">
            <p style="color:#065F46;font-size:1rem;font-weight:700;margin:0;">✅ All user accounts are up to date. No pending approvals.</p>
        </div>
        """, unsafe_allow_html=True)

    # Approved users list
    with st.expander("👥 Manage Approved Users", expanded=False):
        users_df = load_users()
        display_users = users_df[["username"]].copy() if "username" in users_df.columns else users_df
        admin_row = pd.DataFrame([["admin", "(built-in)"]], columns=["username", "type"])
        if "username" in display_users.columns:
            display_users["type"] = "registered"
            display_users = pd.concat([admin_row, display_users], ignore_index=True)
        st.dataframe(display_users, use_container_width=True, hide_index=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ── Patient analytics ─────────────────────────────────────────────────
    if not os.path.exists(PATIENTS_FILE):
        st.info("No patient records yet. Run your first prediction to see analytics here!")
        return

    data = pd.read_csv(PATIENTS_FILE)
    if data.empty:
        st.info("No patient records found.")
        return

    data["Risk"] = pd.to_numeric(data["Risk"], errors="coerce").fillna(0)
    data["Age"]  = pd.to_numeric(data["Age"],  errors="coerce").fillna(0)

    high_risk_n = int((data["Risk"] > 70).sum())
    disease_n   = data["Prediction"].nunique()

    k1, k2, k3, k4 = st.columns(4)
    with k1: kpi_card("👥", "Total Patients",  str(len(data)),          "#FF6B6B", "#FFF5F5")
    with k2: kpi_card("⚠️", "High Risk Cases", str(high_risk_n),        "#FF9F43", "#FFF8EE")
    with k3: kpi_card("🎯", "Model Accuracy",  f"{_accuracy*100:.1f}%", "#00C9A7", "#E6FAF7")
    with k4: kpi_card("🦠", "Diseases Seen",   str(disease_n),          "#8B5CF6", "#F5F0FF")

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # Existing charts
    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("""<div class="hover-card slide-in" style="background:#fff;border-radius:24px;padding:2rem;
                    box-shadow:var(--shadow-md);border-top:8px solid #FF6B6B;margin-bottom:1.5rem;">
            <h3 style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:900;font-size:1.1rem;
                       color:#0F172A;margin-bottom:1.5rem;">Disease Distribution</h3>""",
            unsafe_allow_html=True)
        dist = data["Prediction"].value_counts().rename_axis("Disease").reset_index(name="Count")
        st.bar_chart(dist.set_index("Disease"), color="#FF6B6B")
        st.markdown("</div>", unsafe_allow_html=True)

    with cc2:
        st.markdown("""<div class="hover-card slide-in" style="background:#fff;border-radius:24px;padding:2rem;
                    box-shadow:var(--shadow-md);border-top:8px solid #00C9A7;margin-bottom:1.5rem;">
            <h3 style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:900;font-size:1.1rem;
                       color:#0F172A;margin-bottom:1.5rem;">Average Risk by Disease</h3>""",
            unsafe_allow_html=True)
        risk_avg = (data.groupby("Prediction")["Risk"]
                        .mean().sort_values(ascending=False)
                        .rename_axis("Disease").reset_index(name="Avg Risk (%)"))
        st.line_chart(risk_avg.set_index("Disease"), color="#00C9A7")
        st.markdown("</div>", unsafe_allow_html=True)

    # Additional advanced analytics
    if MODEL_READY and _feature_importances is not None:
        st.markdown("<hr style='border:none;border-top:2px dashed #E2E8F0;margin:3rem 0;'>", unsafe_allow_html=True)
        st.markdown("""<h2 class="slide-in" style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.8rem;
            font-weight:900;color:#0F172A;margin-bottom:1.5rem;">📊 Advanced Model Insights</h2>""",
            unsafe_allow_html=True)

        col_fi, col_corr = st.columns(2)
        with col_fi:
            st.markdown("#### 🌲 Feature Importance (Random Forest)")
            if PLOTLY_OK:
                fi_df = pd.DataFrame({"Feature": _feature_cols, "Importance": _feature_importances})
                fi_df = fi_df.sort_values("Importance", ascending=True)
                fig = px.bar(fi_df, x="Importance", y="Feature", orientation='h',
                             title="Top Predictive Features", color="Importance",
                             color_continuous_scale="viridis")
                fig.update_layout(height=400, margin=dict(l=0, r=0, t=40, b=0))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Install plotly for interactive feature importance chart.")
                fi_df = pd.DataFrame({"Feature": _feature_cols, "Importance": _feature_importances})
                fi_df = fi_df.sort_values("Importance", ascending=False).head(10)
                st.dataframe(fi_df, use_container_width=True)

        with col_corr:
            st.markdown("#### 🔗 Correlation Heatmap (Numeric Features)")
            if MATPLOTLIB_OK and PLOTLY_OK:
                numeric_cols = ['Age', 'Hemoglobin', 'Fetal_Hemoglobin', 'RDW_CV', 'Serum_Ferritin',
                                'BRCA1_Expression', 'Sweat_Chloride', 'Sickled_RBC_Percent', 'IL6_Level']
                available_num = [c for c in numeric_cols if c in data.columns or (data['Features'].notna().any() and c in ['Age'])]
                corr_data = data[['Age', 'Risk']].dropna()
                if len(corr_data) > 1:
                    corr = corr_data.corr()
                    fig_corr = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale="RdBu_r",
                                         title="Correlation: Age vs Risk")
                    st.plotly_chart(fig_corr, use_container_width=True)
                else:
                    st.info("Not enough numeric data for correlation heatmap.")
            else:
                st.warning("Install matplotlib & plotly for correlation heatmap.")

        st.markdown("#### 📈 Patient Risk Trend Over Time")
        if "Name" in data.columns and "Date" in data.columns:
            unique_patients = data["Name"].unique()
            if len(unique_patients) > 0:
                selected_patient = st.selectbox("Select Patient for Trend Analysis", unique_patients)
                patient_data = data[data["Name"] == selected_patient].copy()
                patient_data["Date"] = pd.to_datetime(patient_data["Date"], errors="coerce")
                patient_data = patient_data.dropna(subset=["Date"]).sort_values("Date")
                if not patient_data.empty:
                    if PLOTLY_OK:
                        fig_trend = px.line(patient_data, x="Date", y="Risk", markers=True,
                                            title=f"Risk Progression for {selected_patient}",
                                            labels={"Risk": "Risk Score (%)", "Date": "Examination Date"})
                        fig_trend.update_traces(line_color="#FF6B6B", marker_color="#FF9F43")
                        st.plotly_chart(fig_trend, use_container_width=True)
                    else:
                        st.line_chart(patient_data.set_index("Date")["Risk"])
                else:
                    st.info("No valid dates for this patient.")
            else:
                st.info("No patient names available.")
        else:
            st.info("Patient name or date data missing for trend analysis.")

    # Table
    st.markdown("""<div class="hover-card slide-in" style="background:#fff;border-radius:24px;padding:2rem;
                box-shadow:var(--shadow-lg);border-top:8px solid #FF9F43;margin-top:2rem;margin-bottom:1.5rem;">
        <h3 style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:900;font-size:1.1rem;
                   color:#0F172A;margin-bottom:1.5rem;">Recent Patient Records</h3>""",
        unsafe_allow_html=True)
    show_cols = [c for c in ["Name","Age","Gender","Email","Phone","Prediction","Risk","Date"]
                 if c in data.columns]
    st.dataframe(
        data[show_cols].sort_values("Date", ascending=False).head(20),
        use_container_width=True, hide_index=True
    )
    st.markdown("</div>", unsafe_allow_html=True)

    csv_bytes = data.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Export All Records as CSV",
        csv_bytes,
        "genai_patients_export.csv",
        "text/csv",
        use_container_width=True,
        key="export_csv"
    )

# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: NEARBY DOCTORS
# ═════════════════════════════════════════════════════════════════════════════
def page_doctors():
    page_heading("Find Nearby Specialists", "Locate hospitals and clinics near any global location")

    _, c2, _ = st.columns([1, 2.2, 1])
    with c2:
        st.markdown("""
        <div class="hover-card pop-in" style="background:#fff;border-radius:32px;padding:2.5rem;
                    box-shadow:var(--shadow-lg);border-top:8px solid #54A0FF;margin-bottom:2rem;">
            <h3 style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:900;
                       color:#0F172A;margin-bottom:1.5rem;font-size:1.3rem;">Search Location</h3>
        """, unsafe_allow_html=True)

        location   = st.text_input("City / State / ZIP / Country",
                                    placeholder="e.g. Chennai, Tamil Nadu, India", key="loc_in")
        radius_km  = st.select_slider("Search Radius (km)", [5,10,15,20,30,50], value=10, key="loc_rad")
        fac_types  = st.multiselect("Facility Types", ["Hospital","Clinic","Pharmacy"],
                                     default=["Hospital","Clinic"], key="loc_type")
        
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        search_btn = st.button("Search Healthcare Facilities", use_container_width=True, key="srch_btn")
        st.markdown("</div>", unsafe_allow_html=True)

        if search_btn:
            if not location.strip():
                st.warning("Please enter a location.")
                return
            if not GEOPY_OK:
                st.error("Install **geopy** (`pip install geopy`) to enable location search.")
                return
            if not fac_types:
                st.warning("Select at least one facility type.")
                return

            with st.spinner(f"Scanning satellite data near **{location}**..."):
                try:
                    geo        = Nominatim(user_agent="genai_health_v3", timeout=10)
                    geo_result = geo.geocode(location.strip())
                    if not geo_result:
                        st.error("Location not found. Try a more specific address.")
                        return

                    lat, lon = geo_result.latitude, geo_result.longitude
                    radius_m = radius_km * 1000
                    type_map = {"Hospital": "hospital", "Clinic": "clinic", "Pharmacy": "pharmacy"}

                    filters = "".join(
                        f'node["amenity"="{type_map[t]}"](around:{radius_m},{lat},{lon});'
                        for t in fac_types
                    )
                    query = f"[out:json];({filters});out body;"
                    resp  = requests.get("https://overpass-api.de/api/interpreter",
                                          params={"data": query}, timeout=20)
                    resp.raise_for_status()
                    elements = resp.json().get("elements", [])

                    if elements:
                        st.success(f"Found **{len(elements)}** facilities within {radius_km} km")
                        badge_colors = {"Hospital":"#FF6B6B","Clinic":"#00C9A7","Pharmacy":"#8B5CF6"}

                        for elem in elements[:12]:
                            tags   = elem.get("tags", {})
                            f_name = tags.get("name", "Healthcare Facility")
                            f_type = tags.get("amenity","healthcare").replace("_"," ").title()
                            f_ph   = tags.get("phone", tags.get("contact:phone","-"))
                            f_web  = tags.get("website", tags.get("contact:website",""))
                            f_hrs  = tags.get("opening_hours","")
                            bc     = badge_colors.get(f_type,"#54A0FF")
                            wlink  = (f"<a href='{f_web}' target='_blank' style='color:#54A0FF;font-size:.85rem;font-weight:700;'>Website</a>") if f_web else ""

                            st.markdown(f"""
                            <div class="hover-card fade-up" style="background:#F8FAFC;border-radius:20px;padding:1.4rem;
                                        margin-bottom:1rem;border-left:6px solid {bc};
                                        box-shadow:var(--shadow-md);">
                                <div style="display:flex;align-items:flex-start;gap:1.2rem;">
                                    <span style="font-size:2.2rem;flex-shrink:0;text-shadow:0 4px 10px rgba(0,0,0,0.1);">🏥</span>
                                    <div style="flex:1;">
                                        <div style="display:flex;align-items:center;gap:.6rem;flex-wrap:wrap;margin-bottom:.4rem;">
                                            <h4 style="font-family:'Plus Jakarta Sans',sans-serif;color:#0F172A;
                                                       margin:0;font-size:1.05rem;font-weight:800;">{f_name}</h4>
                                            <span style="background:{bc};color:#fff;padding:.2rem .8rem;
                                                         border-radius:99px;font-size:.7rem;font-weight:800;
                                                         box-shadow:0 2px 8px {bc}50;">{f_type}</span>
                                        </div>
                                        <p style="color:#475569;font-size:.85rem;font-weight:500;margin:0;">
                                            Phone: {f_ph}
                                            {" | Hours: " + f_hrs if f_hrs else ""}
                                            {" " + wlink if wlink else ""}
                                        </p>
                                    </div>
                                </div>
                            </div>""", unsafe_allow_html=True)
                    else:
                        st.warning(f"No facilities found within {radius_km} km. Try increasing the radius.")

                except requests.exceptions.Timeout:
                    st.error("Request timed out. Please try again.")
                except requests.exceptions.RequestException as e:
                    st.error(f"Network error: {e}")
                except Exception as e:
                    st.error(f"Unexpected error: {e}")

# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: ABOUT 
# ═════════════════════════════════════════════════════════════════════════════
def page_about():
    page_heading("About GenAI Health", "Our mission, technology, and model details")

    a1, a2 = st.columns([1.6, 1])
    with a1:
        st.markdown("""
        <div class="hover-card slide-in" style="background:#fff;border-radius:24px;padding:2.5rem;
                    box-shadow:var(--shadow-lg);border-top:8px solid #FF6B6B;margin-bottom:1.5rem;">
            <h3 style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:900;color:#0F172A;margin-bottom:1.2rem;font-size:1.3rem;">Our Mission</h3>
            <p style="color:#475569;line-height:1.8;font-size:1rem;font-weight:500;">
                GenAI Health democratises access to genetic risk screening.
                By combining clinical biomarkers with state-of-the-art machine learning,
                we give healthcare professionals and patients actionable insights previously
                available only in specialised genetic labs.
            </p>
            <p style="color:#475569;line-height:1.8;font-size:1rem;font-weight:500;margin-top:1rem;">
                Our Random Forest classifier is trained on thousands of annotated
                genetic profiles covering five major hereditary conditions — delivering
                rapid, explainable predictions with high sensitivity and specificity.
            </p>
        </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="hover-card slide-in" style="background:#fff;border-radius:24px;padding:2.5rem;
                    box-shadow:var(--shadow-lg);border-top:8px solid #00C9A7;margin-bottom:1.5rem;animation-delay:0.1s;">
            <h3 style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:900;color:#0F172A;margin-bottom:1.5rem;font-size:1.3rem;">Technology Stack</h3>
        """, unsafe_allow_html=True)
        stack = [
            ("Python 3.10+",       "Core language"),
            ("Streamlit",          "Web framework"),
            ("scikit-learn",       "Random Forest ML"),
            ("Pandas / NumPy",     "Data processing"),
            ("fpdf2",              "PDF generation"),
            ("geopy + Overpass",   "Geolocation & mapping"),
            ("Plotly / Matplotlib","Interactive visualizations"),
        ]
        for tech, desc in stack:
            st.markdown(f"""
            <div class="fade-up" style="display:flex;align-items:center;gap:.9rem;padding:1rem .5rem;border-bottom:1px solid #F1F5F9;">
                <div>
                    <span style="font-weight:800;color:#0F172A;font-size:.95rem;">{tech}</span>
                    <span style="color:#64748B;font-size:.88rem;font-weight:500;margin-left:.6rem;">— {desc}</span>
                </div>
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with a2:
        acc_disp  = f"{_accuracy*100:.2f}%" if MODEL_READY else "N/A"
        feat_disp = str(len(_feature_cols)) if _feature_cols else "-"
        st.markdown(f"""
        <div class="hover-card slide-in" style="background:linear-gradient(135deg,#0F172A,#1E293B);
                    border-radius:24px;padding:2.5rem;color:#fff;margin-bottom:1.5rem;
                    box-shadow: 0 15px 40px rgba(15,23,42,.2);animation-delay:0.2s;">
            <h3 style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:900;font-size:1.1rem;
                       margin-bottom:1.8rem;color:#94A3B8;text-transform:uppercase;letter-spacing:.1em;">Model Stats</h3>
        """, unsafe_allow_html=True)
        for label, value in [
            ("Algorithm",    "Random Forest"),
            ("Estimators",   "200 trees"),
            ("Test Accuracy", acc_disp),
            ("Features",     feat_disp),
            ("Diseases",     "5 classes"),
            ("Split",        "80% train / 20% test"),
            ("Stratified",   "Yes"),
            ("Scaling",      "StandardScaler"),
        ]:
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;padding:.8rem 0;border-bottom:1px solid rgba(255,255,255,0.05);">
                <span style="color:#94A3B8;font-size:.88rem;font-weight:600;">{label}</span>
                <span style="color:#F1F5F9;font-weight:800;font-size:.88rem;">{value}</span>
            </div>""", unsafe_allow_html=True)

        st.markdown(f"""</div>
        <div class="hover-card slide-in" style="background:linear-gradient(135deg,#FF6B6B,#FF9F43);
                    border-radius:24px;padding:2.5rem;text-align:center;color:#fff;
                    box-shadow: 0 15px 40px rgba(255,107,107,.3);animation-delay:0.3s;">
            <div style="font-size:3rem;margin-bottom:1rem;text-shadow:0 4px 10px rgba(0,0,0,0.1);" class="pulse">⚠️</div>
            <h3 style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:900;margin-bottom:.8rem;font-size:1.3rem;">Disclaimer</h3>
            <p style="font-size:.9rem;font-weight:600;line-height:1.7;opacity:.95;margin:0;">
                This tool is for research and screening only.
                All results must be confirmed by a qualified medical professional
                before any clinical decisions are made.
            </p>
        </div>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
#  SIDEBAR 
# ═════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="slide-in" style="padding:2.5rem 1rem 2rem;text-align:center;">
        <div style="font-size:3.5rem;margin-bottom:.5rem;text-shadow:0 4px 15px rgba(255,255,255,0.1);" class="pulse">🧬</div>
        <h2 style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.4rem;
                   font-weight:900;color:#F1F5F9;margin:0 0 .3rem;letter-spacing:-0.02em;">GenAI Health</h2>
        <p style="color:#94A3B8;font-size:.85rem;font-weight:600;margin:0;">AI Genetic Screening v3.2</p>
        <div style="height:3px;
                    background:linear-gradient(90deg,#FF6B6B,#FF9F43,#00C9A7,#54A0FF,#8B5CF6);
                    border-radius:99px;margin-top:1.5rem;box-shadow:0 2px 10px rgba(255,107,107,0.3);"></div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.logged_in:
        admin_badge = " 👑" if is_admin(st.session_state.username) else ""
        st.markdown(f"""
        <div class="pop-in" style="background:rgba(0,201,167,.15);border-radius:16px;padding:1rem 1.2rem;
                    margin-bottom:1.5rem;border:1px solid rgba(0,201,167,.4);
                    box-shadow:0 4px 15px rgba(0,201,167,.1);">
            <span style="color:#00C9A7;font-size:.9rem;font-weight:800;">
                Logged in: {st.session_state.username}{admin_badge}
            </span>
        </div>
        """, unsafe_allow_html=True)

        if is_admin(st.session_state.username):
            nav_options = [
                "🏠 Home", "🧬 Predict Disease", "📊 Dashboard",
                "🗺️ Nearby Doctors", "ℹ️ About", "🚪 Logout"
            ]
        else:
            nav_options = [
                "🏠 Home", "🧬 Predict Disease",
                "🗺️ Nearby Doctors", "ℹ️ About", "🚪 Logout"
            ]
    else:
        nav_options = ["🏠 Home", "🔐 Login", "✨ Register", "ℹ️ About"]

    selected = st.selectbox("Navigate to", nav_options, key="nav_sel")
    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # Pending badge for admin
    if st.session_state.logged_in and is_admin(st.session_state.username):
        pending_count_sidebar = len(load_pending())
        if pending_count_sidebar > 0:
            st.markdown(f"""
            <div class="fade-up" style="background:rgba(255,159,67,.2);border-radius:16px;padding:.9rem 1.2rem;
                        border:1px solid rgba(255,159,67,.4);margin-bottom:1rem;
                        box-shadow:0 4px 15px rgba(255,159,67,.15);">
                <div style="color:#FF9F43;font-size:.85rem;font-weight:800;margin-bottom:.2rem;">
                    ⏳ {pending_count_sidebar} Pending Approval{"s" if pending_count_sidebar > 1 else ""}
                </div>
                <div style="color:#94A3B8;font-size:.78rem;font-weight:500;">Go to Dashboard to review</div>
            </div>""", unsafe_allow_html=True)

    if MODEL_READY:
        st.markdown(f"""
        <div class="fade-up" style="background:rgba(0,201,167,.15);border-radius:16px;padding:1rem 1.2rem;
                    border:1px solid rgba(0,201,167,.35);box-shadow:0 4px 15px rgba(0,201,167,.1);">
            <div style="color:#00C9A7;font-size:.85rem;font-weight:800;margin-bottom:.3rem;">AI Model Active</div>
            <div style="color:#94A3B8;font-size:.78rem;font-weight:600;">
                Accuracy: {_accuracy*100:.1f}% | {len(_feature_cols) if _feature_cols else "?"} features
            </div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="fade-up" style="background:rgba(255,107,107,.15);border-radius:16px;padding:1rem 1.2rem;
                    border:1px solid rgba(255,107,107,.4);box-shadow:0 4px 15px rgba(255,107,107,.15);">
            <div style="color:#FF6B6B;font-size:.85rem;font-weight:800;margin-bottom:.3rem;">Dataset not found</div>
            <div style="color:#94A3B8;font-size:.78rem;font-weight:600;">Add {DATASET_FILE} to working dir</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="slide-in" style="margin-top:3rem;text-align:center;">
        <p style="color:#475569;font-size:.75rem;font-weight:600;">2026 GenAI Health System</p>
    </div>
    """, unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
#  ROUTER
# ═════════════════════════════════════════════════════════════════════════════
route = " ".join(selected.split(" ")[1:]).strip()

if route == "Home":
    page_home()
elif route == "Login":
    if st.session_state.logged_in:
        st.info("You are already logged in. Use the sidebar to navigate.")
    else:
        page_login()
elif route == "Register":
    if st.session_state.logged_in:
        st.info("You are already logged in. Use the sidebar to navigate.")
    else:
        page_register()
elif route == "Predict Disease":
    if not st.session_state.logged_in:
        st.warning("Please login to access Disease Prediction.")
        page_login()
    else:
        page_predict()
elif route == "Dashboard":
    if not st.session_state.logged_in:
        st.warning("Please login to access the Dashboard.")
        page_login()
    elif not is_admin(st.session_state.username):
        st.error("Access denied. The Dashboard is restricted to administrators only.")
    else:
        page_dashboard()
elif route == "Nearby Doctors":
    if not st.session_state.logged_in:
        st.warning("Please login to use the Doctor Finder.")
        page_login()
    else:
        page_doctors()
elif route == "About":
    page_about()
elif route == "Logout":
    st.session_state.logged_in = False
    st.session_state.username  = ""
    st.success("Logged out successfully.")
    st.rerun()