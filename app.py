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
    /* 1. Ocultar menús nativos principales, barra superior y sidebar */
    section[data-testid="stSidebar"]  { display:none !important; }
    #MainMenu                          { display:none !important; }
    footer                               { display:none !important; }
    header[data-testid="stHeader"]     { display:none !important; }
    
    /* 2. Ajuste del contenedor principal de la aplicación */
    .block-container { padding-top:1.5rem !important; max-width:680px !important; }
    :root { --jb-blue:#0A4DA1; --jb-orange:#F5622E; }
    
    /* 3. Estilos de la interfaz de Jobakis */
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

    /* 4. EL CORTE DEFINITIVO: Elimina por completo los botones flotantes inferiores de Streamlit y widgets de desarrollo */
    #ConnectionStatus, 
    [data-testid="stStatusWidget"], 
    .stDeployButton, 
    div[class*="stAppDeployButton"],
    iframe[src*="identity"],
    div[data-testid="stToolbar"],
    div[class*="stViewerBadge"],
    footer a {
        display: none !important;
        opacity: 0 !important;
        visibility: hidden !important;
        pointer-events: none !important;
    }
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

@st.cache_data(ttl=600)
def analyze_cv(cv_text: str) -> dict:
    client = genai.Client(api_key=get_gemini_key())
    
    prompt = (
        "Eres un experto en ATS y reclutamiento en Mexico.\n"
        "Analiza el siguiente CV. Devuelve SOLO un JSON puro (sin markdown, sin bloques de codigo):\n"
        "{\n"
        '  "score": 0,\n'
        '  "score_label": "Debil o Regular o Bueno o Excelente",\n'
        '  "summary": "resumen en maximo 2 oraciones",\n'
        '  "keywords_found": ["kw1", "kw2"],\n'
        '  "keywords_missing": ["kw1", "kw2"],\n'
        '  "tips": [\n'
        '    {"title": "titulo", "action_verb": "verbo", "description": "consejo 1-2 lineas"}\n'
        '  ],\n'
        '  "format_issues": ["problema 1"]\n'
        "}\n\n"
        f"CV Texto:\n{cv_text[:3500]}"
    )
    
    resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    raw = resp.text.strip()
    
    for block in ["```json", "```JSON", "```"]:
        if block in raw:
            try:
                raw = raw.split(block)[1].split("```")[0].strip()
            except Exception:
                pass
                
    return json.loads(raw)

def score_donut(score: int, score_label: str) -> go.Figure:
    color_map = {"Excelente":"#0A4DA1","Bueno":"#27AE60","Regular":"#E67E22","Débil":"#C0392B"}
    c = color_map.get(score_label, "#0A4DA1")
    fig = go.Figure(data=[go.Pie(
        values=[score, 100-score], hole=0.72,
        marker=dict(colors=[c,"#E8EEF9"], line=dict(width=0)),
        textinfo="none", hoverinfo="none", sort=False)])
    fig.update_layout(showlegend=False, margin=dict(t=10,b=10,l=10,r=10), width=200, height=200,
        annotations=[dict(text=f"<b>{score}</b><br><span style='font-size:10px'>/100</span>",
                          x=0.5,y=0.5,font_size=26,showarrow=False,font=dict(color=c))])
    return fig

_CHUNK = 490

def pack_metadata(name, email, score, summary, full_json):
    js = json.dumps(full_json, ensure_ascii=False)
    chunks = [js[i:i+_CHUNK] for i in range(0, len(js), _CHUNK)][:15]
    meta = {"name":name[:490],"email":email[:490],"score":str(score),
            "summary":summary[:490],"total_chunks":str(len(chunks))}
    for i,c in enumerate(chunks): meta[f"a{i}"] = c
    return meta

def unpack_metadata(meta):
    try:
        total = int(meta.get("total_chunks","0"))
        js = "".join(meta.get(f"a{i}","") for i in range(total))
        fj = json.loads(js)
        return {"name":meta.get("name",""),"email":meta.get("email",""),
                "score":int(meta.get("score","0")),"summary":meta.get("summary",""),"full_json":fj}
    except Exception:
        return None

def create_checkout(lead_id, name, email, score, summary, full_json):
    if not stripe.api_key: return None
    app_url = get_app_url()
    meta = pack_metadata(name, email, score, summary, full_json)
    meta["lead_id"] = lead_id[:490]
    sess = stripe.checkout.Session.create(
        payment_method_types=["card"],
        line_items=[{"price_data":{"currency":"mxn","unit_amount":PRICE_MXN_CENTAVOS,
            "product_data":{"name":"Reporte CV Completo — Jobakis","description":"Palabras clave, errores y 3 consejos ATS"}},
            "quantity":1}],
        mode="payment", metadata=meta,
        success_url=app_url+"?session_id={CHECKOUT_SESSION_ID}",
        cancel_url=app_url)
    return sess.url


# ─── Routing ──────────────────────────────────────────────────────────────────
q_session_id = st.query_params.get("session_id","")
if q_session_id and "step" not in st.session_state:
    try:
        sess = stripe.checkout.Session.retrieve(q_session_id)
        if sess.payment_status == "paid":
            lead_data = unpack_metadata(dict(sess.metadata))
            if lead_data:
                _mark_paid_db(sess.metadata.get("lead_id",""))
                st.session_state["step"] = "paid_result"
                st.session_state["lead_data"] = lead_data
    except Exception:
        pass
if "step" not in st.session_state:
    st.session_state["step"] = "upload"


# ══════════════════════════════════════════════════════════════════════════════
# PASO 1 — UPLOAD
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state["step"] == "upload":
    st.markdown("""
    <div style="text-align:center;padding:.5rem 0 1.5rem 0;">
      <div style="font-size:2.4rem;margin-bottom:.4rem;">🎯</div>
      <h1 style="font-size:1.65rem;font-weight:800;color:#0D1B3E;margin:0 0 .4rem 0;">Analiza tu CV con IA — Gratis</h1>
      <p style="color:#6B7280;font-size:.95rem;margin:0;">Descubre tu Score ATS en segundos.</p>
    </div>""", unsafe_allow_html=True)

    with st.form("lead_
