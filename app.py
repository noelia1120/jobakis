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
    
    # Bloque try/except completamente corregido e indentado con 4 espacios obligatorios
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

    with st.form("lead_form"):
        col1, col2 = st.columns(2)
        with col1: name = st.text_input("Nombre completo *", placeholder="Ej. Ana García")
        with col2: email = st.text_input("Correo electrónico *", placeholder="ana@correo.com")
        uploaded = st.file_uploader("Sube tu CV (PDF o Word) *", type=["pdf","docx"])
        submitted = st.form_submit_button("🔍 Obtener mi Score gratuito →", type="primary", use_container_width=True)

    if submitted:
        errors = []
        if not name.strip(): errors.append("El nombre es obligatorio.")
        if not email.strip() or "@" not in email: errors.append("Ingresa un correo válido.")
        if not uploaded: errors.append("Sube tu CV en PDF o Word.")
        for e in errors: st.error(e)
        if not errors:
            with st.spinner("Extrayendo texto del CV…"):
                cv_text = extract_text(uploaded)
            if not cv_text.strip():
                st.error("No se pudo leer el CV. Asegúrate de que el PDF no sea una imagen escaneada.")
            else:
                with st.spinner("La IA está analizando tu perfil… (~15 seg)"):
                    try: result = analyze_cv(cv_text)
                    except Exception as ex: st.error(f"Error al analizar: {ex}"); st.stop()
                lead_id = str(uuid.uuid4())
                _save_lead_db(lead_id, name.strip(), email.strip(),
                              result.get("score",0), result.get("summary",""), result)
                st.session_state["step"] = "free_result"
                st.session_state["lead_id"] = lead_id
                st.session_state["lead_data"] = {"name":name.strip(),"email":email.strip(),
                    "score":result.get("score",0),"summary":result.get("summary",""),"full_json":result}
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PASO 2 — RESULTADO GRATUITO + PAYWALL
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state["step"] == "free_result":
    lead = st.session_state["lead_data"]
    score = lead["score"]; label = lead["full_json"].get("score_label",""); summary = lead["summary"]
    lead_id = st.session_state.get("lead_id", str(uuid.uuid4()))

    st.markdown(f'<div style="text-align:center;margin-bottom:.5rem;"><p style="color:#6B7280;font-size:.9rem;margin:0;">Hola <strong>{lead["name"].split()[0]}</strong>, aquí está tu análisis ATS:</p></div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1,1.6], gap="medium")
    with col_left:
        st.plotly_chart(score_donut(score, label), use_container_width=False, config={"displayModeBar":False})
        st.markdown(f'<p class="score-label">{label}</p><p style="text-align:center;color:#6B7280;font-size:.8rem;margin-top:.1rem;">Score ATS</p>', unsafe_allow_html=True)
    with col_right:
        st.markdown(f'<div style="padding:.4rem 0;"><h3 style="font-size:1.05rem;font-weight:700;color:#0D1B3E;margin:0 0 .5rem 0;">Primera impresión de tu CV</h3><p style="color:#374151;font-size:.93rem;line-height:1.55;">{summary}</p></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""<div class="locked-box"><div style="font-size:1.8rem;margin-bottom:.4rem;">🔒</div>
      <h3 style="font-size:1.1rem;font-weight:800;color:#0D1B3E;margin:0 0 .5rem 0;">¿Quieres saber exactamente qué errores corregir para subir tu score?</h3>
      <p style="color:#6B7280;font-size:.88rem;margin:.4rem 0 0 0;">Reporte completo: palabras clave · errores de formato · 3 consejos ATS</p></div>""", unsafe_allow_html=True)

    st.markdown("""<div style="filter:blur(5px);pointer-events:none;user-select:none;background:#F8FAFF;border-radius:10px;padding:1rem 1.2rem;margin-bottom:1rem;">
      <p style="color:#0D1B3E;font-weight:600;margin:0 0 .4rem 0;">🔑 Palabras clave faltantes</p>
      <span style="background:#FDECEA;color:#C0392B;padding:3px 10px;border-radius:20px;font-size:.82rem;margin:3px;font-weight:600;display:inline-block;">gestión de proyectos</span>
      <span style="background:#FDECEA;color:#C0392B;padding:3px 10px;border-radius:20px;font-size:.82rem;margin:3px;font-weight:600;display:inline-block;">KPIs</span>
      <p style="color:#0D1B3E;font-weight:600;margin:.8rem 0 .3rem 0;">✏️ Consejo 1</p>
      <p style="color:#374151;font-size:.9rem;margin:0;">Cuantifica tus logros con métricas...</p></div>""", unsafe_allow_html=True)

    if not stripe.api_key:
        st.warning("Stripe no configurado. Agrega STRIPE_SECRET_KEY en los secrets.")
    else:
        ck = f"checkout_url_{lead_id}"
        if ck not in st.session_state:
            with st.spinner("Preparando pago seguro…"):
                try:
                    url = create_checkout(lead_id, lead["name"], lead["email"], score, summary, lead["full_json"])
                    st.session_state[ck] = url
                except Exception as ex: st.error(f"Error Stripe: {ex}"); url = None
        else:
            url = st.session_state[ck]
        if url:
            st.markdown(f"""<div style="text-align:center;padding:.5rem 0 1rem 0;">
              <div style="font-size:2.2rem;font-weight:900;color:#0D1B3E;margin-bottom:.9rem;">$49 <span style="font-size:1rem;font-weight:500;">MXN</span></div>
              <a href="{url}" target="_blank" rel="noopener noreferrer" class="jb-btn">Desbloquear reporte completo →</a>
              <div style="font-size:.78rem;color:#9CA3AF;margin-top:.8rem;">🔒 Pago seguro con Stripe</div></div>""", unsafe_allow_html=True)

    if st.button("← Analizar otro CV", use_container_width=True):
        for k in list(st.session_state.keys()): del st.session_state[k]
        st.query_params.clear(); st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PASO 3 — REPORTE COMPLETO
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state["step"] == "paid_result":
    lead = st.session_state["lead_data"]; result = lead["full_json"]
    score = lead["score"]; label = result.get("score_label","")

    st.markdown(f"""<div style="text-align:center;margin-bottom:1.2rem;">
      <div style="font-size:1.8rem;margin-bottom:.3rem;">🎉</div>
      <h2 style="font-size:1.4rem;font-weight:800;color:#0D1B3E;margin:0 0 .2rem 0;">¡Pago confirmado! Tu reporte completo</h2>
      <p style="color:#6B7280;font-size:.88rem;margin:0;">Guardado para {lead["email"]}</p></div>""", unsafe_allow_html=True)

    col_left, col_right = st.columns([1,1.6], gap="medium")
    with col_left:
        st.plotly_chart(score_donut(score, label), use_container_width=False, config={"displayModeBar":False})
        st.markdown(f'<p class="score-label">{label}</p>', unsafe_allow_html=True)
    with col_right:
        st.markdown(f'<p style="color:#374151;font-size:.93rem;line-height:1.55;">{lead["summary"]}</p>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 🔑 Palabras clave")
    missing = result.get("keywords_missing",[]); found = result.get("keywords_found",[])
    if missing:
        st.markdown("**Faltantes en tu CV**")
        st.markdown(" ".join(f'<span class="kw-missing">✗ {k}</span>' for k in missing), unsafe_allow_html=True)
    if found:
        st.markdown("**Detectadas ✓**")
        st.markdown(" ".join(f'<span class="kw-found">✓ {k}</span>' for k in found), unsafe_allow_html=True)

    issues = result.get("format_issues",[])
    if issues:
        st.markdown("#### ⚠️ Errores de formato")
        for issue in issues: st.markdown(f"- {issue}")

    st.markdown("#### ✏️ Consejos con verbos de acción")
    for tip in result.get("tips",[]):
        st.markdown(f"""<div class="tip-card"><div style="margin-bottom:.3rem;">
          <span class="tip-verb">{tip.get("action_verb","")}</span><strong>{tip.get("title","")}</strong></div>
          <div style="font-size:.9rem;color:#374151;">{tip.get("description","")}</div></div>""", unsafe_allow_html=True)

    st.markdown("""<div style="background:#EFF5FF;border-radius:10px;padding:1rem 1.2rem;margin-top:1rem;text-align:center;">
      <div style="font-size:.9rem;color:#0D1B3E;font-weight:600;">¿Listo para aplicar?</div>
      <div style="font-size:.85rem;color:#6B7280;margin-top:.3rem;">Encuentra vacantes en <a href="https://www.jobakis.co" target="_blank" style="color:#0A4DA1;font-weight:600;">jobakis.co</a></div></div>""", unsafe_allow_html=True)

    if st.button("🔄 Analizar otro CV", use_container_width=True):
        for k in list(st.session_state.keys()): del st.session_state[k]
        st.query_params.clear(); st.rerun()
