import os
import io
import json
import uuid
import streamlit as st
import stripe
import plotly.graph_objects as go
from google import genai

# Intentar importar psycopg2 una sola vez al inicio para mejorar velocidad de BD
try:
    import psycopg2
    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False

# ─── Config ───────────────────────────────────────────────────────────────────
stripe.api_key = st.secrets.get("STRIPE_SECRET_KEY", os.environ.get("STRIPE_SECRET_KEY", ""))
PRICE_MXN_CENTAVOS = 4900

st.set_page_config(
    page_title="Analizador de CV con IA | Jobakis",
    page_icon="🎯",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    section[data-testid="stSidebar"]  { display:none !important; }
    #MainMenu                          { display:none !important; }
    footer                               { display:none !important; }
    header[data-testid="stHeader"]     { display:none !important; }
    .block-container { padding-top:1.5rem !important; max-width:680px !important; }
    :root { --jb-blue:#0A4DA1; --jb-orange:#F5622E; }
    .jb-btn {
        display:inline-block;
        background:linear-gradient(135deg,#F5622E 0%,#d94f24 100%);
        color:#fff !important; font-weight:700; font-size:1.05rem;
        padding:.85rem 2.2rem; border-radius:10px;
        text-decoration:none !important;
        box-shadow:0 4px 15px rgba(245,98,46,.35);
    }
    .locked-box {
        background:#F8FAFF; border:2px dashed #C7D9F5;
        border-radius:12px; padding:1.4rem 1.6rem; margin:1.2rem 0; text-align:center;
    }
    .kw-missing { background:#FDECEA;color:#C0392B;padding:3px 10px;border-radius:20px;
                  font-size:.82rem;display:inline-block;margin:3px;font-weight:600; }
    .kw-found   { background:#E8F5E9;color:#1A8C3A;padding:3px 10px;border-radius:20px;
                  font-size:.82rem;display:inline-block;margin:3px;font-weight:600; }
    .tip-card   { background:#F8FAFF;border-left:4px solid #0A4DA1;border-radius:8px;
                  padding:.9rem 1rem;margin-bottom:.7rem; }
    .tip-verb   { background:#0A4DA1;color:#fff;font-size:.75rem;font-weight:700;
                  padding:2px 8px;border-radius:6px;margin-right:8px; }
    .score-label{ font-size:1rem;font-weight:700;color:#0D1B3E;text-align:center; }
</style>
""", unsafe_allow_html=True)


# ─── DB (opcional) ────────────────────────────────────────────────────────────
DB_AVAILABLE = False

def _try_init_db():
    global DB_AVAILABLE
    if not PSYCOPG2_AVAILABLE:
        return
    db_url = st.secrets.get("DATABASE_URL", os.environ.get("DATABASE_URL", ""))
    if not db_url:
        return
    try:
        conn = psycopg2.connect(db_url, connect_timeout=3)
        with conn.cursor() as cur:
            cur.execute("""CREATE TABLE IF NOT EXISTS cv_leads (
                id TEXT PRIMARY KEY, name TEXT, email TEXT, score INTEGER,
                summary TEXT, full_json TEXT, paid BOOLEAN DEFAULT FALSE,
                created_at TIMESTAMP DEFAULT NOW())""")
        conn.commit(); conn.close()
        DB_AVAILABLE = True
    except Exception:
        DB_AVAILABLE = False

_try_init_db()

def _save_lead_db(lead_id, name, email, score, summary, full_json):
    if not DB_AVAILABLE or not PSYCOPG2_AVAILABLE: return
    try:
        db_url = st.secrets.get("DATABASE_URL", os.environ.get("DATABASE_URL", ""))
        conn = psycopg2.connect(db_url, connect_timeout=3)
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO cv_leads (id,name,email,score,summary,full_json) VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING",
                (lead_id, name, email, score, summary, json.dumps(full_json)))
        conn.commit(); conn.close()
    except Exception:
        pass

def _mark_paid_db(lead_id):
    if not DB_AVAILABLE or not PSYCOPG2_AVAILABLE: return
    try:
        db_url = st.secrets.get("DATABASE_URL", os.environ.get("DATABASE_URL", ""))
        conn = psycopg2.connect(db_url, connect_timeout=3)
        with conn.cursor() as cur:
            cur.execute("UPDATE cv_leads SET paid=TRUE WHERE id=%s", (lead_id,))
        conn.commit(); conn.close()
    except Exception:
        pass


# ─── Helpers ──────────────────────────────────────────────────────────────────

def get_app_url() -> str:
    url = st.secrets.get("APP_URL", os.environ.get("APP_URL", "")).strip().rstrip("/")
    return url + "/" if url else "http://localhost:8501/"

def get_gemini_key() -> str:
    return st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))

def extract_text(file) -> str:
    data = file.read()
    if file.name.lower().endswith(".pdf"):
        import pdfplumber
        text = ""
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                text += (page.extract_text() or "") + "\n"
        return text
    elif file.name.lower().endswith(".docx"):
        from docx import Document
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)
    return ""

# Agregamos caché para que análisis idénticos no saturen la app ni cobren API extra
@st.cache_data(ttl=600)
def analyze_cv(cv_text: str) -> dict:
    client = genai.Client(api_key=get_gemini_key())
    prompt = f"""Eres un experto en ATS y reclutamiento en México.
Analiza el siguiente CV. Devuelve SOLO un JSON puro (sin markdown):
{{
  "score": <0-100>,
  "score_label": "<Débil|Regular|Bueno|Excelente>",
  "summary": "<máximo 2 oraciones>",
  "keywords_found": ["kw1","kw2","kw3","kw4","kw5"],
  "keywords_missing": ["kw1","kw2","kw3","kw4","kw5","kw6"],
  "tips": [
    {{"title":"<título>","action_verb":"<verbo>","description":"<consejo 1-2 líneas>"}},
    {{"title":"...","action_verb":"...","description":"..."}},
    {{"title":"...","action_verb":"...","description":"..."}}
  ],
  "format_issues": ["<problema 1>","<problema 2>","<problema 3>"]
}}
Score: 80-100=Excelente, 60-79=Bueno, 40-59=Regular, 0-39=Débil
CV:\n{cv_text[:3500]}"""
    
    resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    raw = resp.text.strip()
    
    # Limpieza segura para extraer el bloque JSON sin conflictos de comillas invertidas
    if "```json" in raw:
        raw = raw.split("```json")[1].split("```")[0].strip()
    elif "```" in raw:
        raw = raw.split("
