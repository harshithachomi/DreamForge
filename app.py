from dotenv import load_dotenv
import os
import io
import base64
import sqlite3
import uuid
from pathlib import Path
from datetime import datetime

import streamlit as st

# Load local environment variables.
load_dotenv()

# Optional Gemini text connection (kept for compatibility with the original project).
try:
    from google import genai
except Exception:
    genai = None

# Free-tier image generation uses Hugging Face Inference Providers.
try:
    from huggingface_hub import InferenceClient
except Exception:
    InferenceClient = None

APP_NAME = "dreamforage"
ROOT = Path(__file__).parent
ICON = ROOT / "assets" / "dream_forge_logo.svg"
LEGACY_ICON = ROOT / "assets" / "dream_forge_icon.png"
DATA = ROOT / "data"
IMAGES = DATA / "generated_images"
DB = DATA / "dream_forge.db"
IMAGES.mkdir(parents=True, exist_ok=True)

# Dreamy pastel visual system: blush pink, lavender, cream, baby blue.
BLUSH = "#F4C9D7"
BLUSH_DEEP = "#D982A0"
LAVENDER = "#D9D1F5"
LAVENDER_DEEP = "#8D7ACF"
CREAM = "#FFF8EF"
BABY_BLUE = "#CFE8F8"
BLUE_DEEP = "#78A9CF"
TEXT = "#252442"
MUTED = "#74738B"
LINE = "rgba(113,102,160,.16)"

st.set_page_config(
    page_title=APP_NAME,
    page_icon=str(ICON) if ICON.exists() else "✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- AI configuration ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-3.6-flash").strip()

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
HF_IMAGE_MODEL = os.getenv("HF_IMAGE_MODEL", "Qwen/Qwen-Image").strip()
HF_EDIT_MODEL = os.getenv("HF_EDIT_MODEL", "Qwen/Qwen-Image-Edit").strip()

gemini_client = None
_gemini_error = ""
if GEMINI_API_KEY and genai:
    try:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception as exc:
        _gemini_error = str(exc)

hf_client = None
_hf_error = ""
if HF_TOKEN and InferenceClient:
    try:
        # "auto" routes to an available Inference Provider and uses the
        # monthly Hugging Face included credits before any paid usage.
        hf_client = InferenceClient(api_key=HF_TOKEN, provider="auto")
    except Exception as exc:
        _hf_error = str(exc)

# Backwards-compatible aliases used by the original UI.
client = gemini_client
API_KEY = GEMINI_API_KEY
IMAGE_MODEL = HF_IMAGE_MODEL

# ---------- Local database ----------
def connect():
    con = sqlite3.connect(DB)
    con.execute("""
        CREATE TABLE IF NOT EXISTS creations(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT, prompt TEXT, style TEXT, filename TEXT,
            favorite INTEGER DEFAULT 0, collection TEXT DEFAULT 'All Creations',
            created_at TEXT
        )
    """)
    con.commit()
    return con

def all_creations():
    con = connect()
    rows = con.execute(
        "SELECT id,title,prompt,style,filename,favorite,collection,created_at "
        "FROM creations ORDER BY id DESC"
    ).fetchall()
    con.close()
    return rows

def add_creation(title, prompt, style, filename="", collection="All Creations"):
    con = connect()
    con.execute(
        "INSERT INTO creations(title,prompt,style,filename,collection,created_at) VALUES(?,?,?,?,?,?)",
        (title, prompt, style, filename, collection, datetime.now().isoformat(timespec="seconds")),
    )
    con.commit()
    con.close()

def flip_favorite(row_id):
    con = connect()
    con.execute(
        "UPDATE creations SET favorite=CASE WHEN favorite=1 THEN 0 ELSE 1 END WHERE id=?",
        (row_id,),
    )
    con.commit()
    con.close()

# ---------- AI helpers ----------
def gemini_ready():
    """Compatibility name: image generation is ready when HF is configured."""
    return hf_client is not None

def _auth_help(exc):
    msg = str(exc)
    low = msg.lower()
    if "401" in low or "unauthorized" in low or "invalid token" in low:
        return (
            "Hugging Face authentication failed. HF_TOKEN must be a Hugging Face "
            "User Access Token with Inference Providers permission."
        )
    if "402" in low or "payment required" in low or "credits" in low:
        return (
            "Hugging Face has no remaining included inference credits for this account. "
            "Free accounts receive a small monthly credit allowance; no payment is required "
            "until those credits are exhausted, but generation cannot continue after the allowance is used."
        )
    return msg

def ask_gemini(text):
    """Use Gemini when configured; otherwise keep the app fully usable with local prompting."""
    if gemini_client:
        try:
            result = gemini_client.models.generate_content(model=TEXT_MODEL, contents=text)
            return (getattr(result, "text", "") or "").strip()
        except Exception as exc:
            raise RuntimeError(_auth_help(exc)) from exc
    # No paid text API is required for the app to work. The structured prompt
    # builder below handles prompt enhancement locally.
    return ""

def optimize_prompt(idea, style, mood, light, camera, detail):
    # If Gemini text is configured, preserve the original prompt-director behavior.
    if gemini_client:
        result = ask_gemini(f"""
You are Dream Forge AI's prompt director.
Turn this rough idea into one polished image prompt.

IDEA: {idea}
STYLE: {style}
MOOD: {mood}
LIGHTING: {light}
CAMERA: {camera}
DETAIL: {detail}

Include subject, environment, composition, perspective, lighting,
materials, atmosphere, color direction, depth and important details.
Return only the final image prompt.
""")
        if result:
            return result

    # Free/local fallback: no Gemini text API required.
    return (
        f"{idea.strip()}. "
        f"Visual style: {style}. Mood: {mood}. Lighting: {light}. "
        f"Camera and composition: {camera}. Detail level: {detail}. "
        "Create a polished, coherent scene with strong subject separation, "
        "believable materials, atmospheric depth, cinematic composition, "
        "careful perspective, refined color harmony, and high visual detail."
    )

def _dimensions_for_ratio(aspect_ratio, image_size):
    # HF image providers accept width/height rather than Gemini's 1K/2K/4K controls.
    # Keep free-tier requests reasonably sized.
    base = {"1K": 1024, "2K": 1536, "4K": 2048}.get(str(image_size).upper(), 1024)
    ratios = {
        "1:1": (1, 1),
        "16:9": (16, 9),
        "9:16": (9, 16),
        "4:3": (4, 3),
        "3:4": (3, 4),
        "3:2": (3, 2),
        "2:3": (2, 3),
        "21:9": (21, 9),
    }
    rw, rh = ratios.get(aspect_ratio, (1, 1))
    if rw >= rh:
        width = base
        height = max(512, int(round(base * rh / rw / 64) * 64))
    else:
        height = base
        width = max(512, int(round(base * rw / rh / 64) * 64))
    return width, height

def generate_image(prompt, aspect_ratio="1:1", image_size="1K"):
    """Generate an image through Hugging Face Inference Providers."""
    if not hf_client:
        if HF_TOKEN and _hf_error:
            raise RuntimeError(_auth_help(_hf_error))
        raise RuntimeError(
            "Free image generation is not connected. Add HF_TOKEN to .env "
            "using a Hugging Face User Access Token with Inference Providers permission."
        )

    width, height = _dimensions_for_ratio(aspect_ratio, image_size)
    try:
        image = hf_client.text_to_image(
            prompt=prompt,
            model=HF_IMAGE_MODEL,
            width=width,
            height=height,
        )
    except Exception as exc:
        raise RuntimeError(_auth_help(exc)) from exc

    if image is None:
        raise RuntimeError("The image provider returned no image.")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()

# ---------- Session ----------
if "page" not in st.session_state:
    st.session_state.page = "Overview"
if "prompt" not in st.session_state:
    st.session_state.prompt = ""
if "enhanced" not in st.session_state:
    st.session_state.enhanced = ""
if "last_image" not in st.session_state:
    st.session_state.last_image = None
if "last_filename" not in st.session_state:
    st.session_state.last_filename = ""
if "authenticated" not in st.session_state:
    st.session_state.authenticated = True
if "username" not in st.session_state:
    st.session_state.username = "Guest"
st.session_state.theme = "light"

# ---------- Auth (lightweight demo login, not for production) ----------
AUTH_USER = os.getenv("DFA_USERNAME", "admin").strip()
AUTH_PASS = os.getenv("DFA_PASSWORD", "dreamforge123").strip()

# ---------- Styling ----------
CSS = """
<style>
*{box-sizing:border-box}
:root{
  --bg:#FBF8F5;--surface:#FFFDF9;--surface-2:#F8F1EE;--text:#3B3458;--muted:#7D7893;
  --blush:#F6CAD9;--blush-deep:#D98AA7;--lav:#DCD4F7;--lav-deep:#8E7ACB;--blue:#CFE8F8;--blue-deep:#78A9CF;
  --cream:#FFF8EF;--line:rgba(126,111,171,.16);--shadow:rgba(126,111,171,.12);--input:#FFFCF8
}
html:has(.dfa-theme-dark){
  --bg:#29263B;--surface:#353149;--surface-2:#403951;--text:#F9F2F5;--muted:#CEC6D8;
  --blush:#68485A;--blush-deep:#E8A3BC;--lav:#554C78;--lav-deep:#B9A9F0;--blue:#3C5C70;--blue-deep:#A7D3EF;
  --cream:#3A3448;--line:rgba(246,235,244,.15);--shadow:rgba(92,77,126,.24);--input:#3D3850
}
html,body,[data-testid="stAppViewContainer"],[data-testid="stApp"]{background:var(--bg)!important;color:var(--text)!important}
[data-testid="stHeader"]{background:transparent;height:0;z-index:0}
[data-testid="stMainBlockContainer"]{max-width:1220px!important;margin:0 auto!important;padding:0 28px 54px!important}
.block-container{padding-top:0!important}
[data-testid="stToolbar"]{background:transparent!important}
[data-testid="stAppDeployButton"]{display:none!important}

/* Sticky top bar */
.stHorizontalBlock:has(.dfa-topbar-brand){position:sticky;top:0;z-index:1000;padding:0 12px;margin:0 -28px 26px;background:color-mix(in srgb,var(--surface) 90%,transparent);border-bottom:1px solid var(--line);backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);box-shadow:0 5px 22px var(--shadow);min-height:66px}
.dfa-topbar-brand{display:flex;align-items:center;gap:10px;padding:10px 0}.dfa-topbar-brand img{width:34px;height:34px;border-radius:10px;object-fit:cover;box-shadow:0 5px 14px rgba(141,122,207,.20)}.dfa-topbar-brand strong{font-size:14px;color:var(--text);line-height:1.1;font-weight:900}.dfa-topbar-brand span{display:block;font-size:9px;letter-spacing:1.15px;text-transform:uppercase;color:var(--muted);font-weight:800;margin-top:3px}.dfa-topbar-center{font-size:12px;font-weight:850;color:var(--text);white-space:nowrap;text-align:center;padding:9px 16px;border:1px solid var(--line);border-radius:999px;background:linear-gradient(90deg,color-mix(in srgb,var(--blush) 42%,var(--surface)),color-mix(in srgb,var(--lav) 42%,var(--surface)));width:max-content;margin:auto}.dfa-topbar-actions{display:flex;align-items:center;justify-content:flex-end}
[data-testid="stPopover"]>button{border-radius:13px!important;border:1px solid var(--line)!important;background:var(--surface)!important;min-height:38px!important;padding:5px 10px!important;color:var(--text)!important;box-shadow:0 4px 14px var(--shadow)!important}

/* Compact dreamy sidebar */
[data-testid="stSidebar"]{width:226px!important;background:linear-gradient(180deg,#F9E5EC 0%,#EEE9FB 48%,#E5F2FA 100%)!important;border-right:1px solid rgba(126,111,171,.13)!important;box-shadow:7px 0 24px rgba(126,111,171,.07)!important}
[data-testid="stSidebar"]>div:first-child{padding:.72rem .58rem!important}
[data-testid="stSidebar"] *{color:#4A4263!important}
html:has(.dfa-theme-dark) [data-testid="stSidebar"]{background:linear-gradient(180deg,#453444 0%,#39364E 48%,#304351 100%)!important;border-right-color:rgba(246,235,244,.10)!important}
html:has(.dfa-theme-dark) [data-testid="stSidebar"] *{color:#F8EFF5!important}
.side-label{font-size:8px;letter-spacing:1.7px;text-transform:uppercase;color:#98677E!important;font-weight:900;margin:11px 9px 6px}.side-note{font-size:9px;color:#7F7890!important;line-height:1.45;padding:10px 9px 2px;opacity:.82;border-top:1px solid rgba(126,111,171,.13);margin-top:8px}
html:has(.dfa-theme-dark) .side-label{color:#E3B4C9!important}html:has(.dfa-theme-dark) .side-note{color:#D1C6D7!important}
[data-testid="stSidebar"] .stButton{margin:0!important}
[data-testid="stSidebar"] .stButton>button{width:100%!important;min-height:36px!important;height:36px!important;text-align:left!important;justify-content:flex-start!important;padding:5px 9px!important;margin:2px 0!important;border-radius:11px!important;border:1px solid transparent!important;background:transparent!important;color:#4A4263!important;box-shadow:none!important;transition:all .16s ease!important}
[data-testid="stSidebar"] .stButton>button:hover{background:linear-gradient(90deg,rgba(246,202,217,.78),rgba(220,212,247,.72))!important;border-color:rgba(255,255,255,.55)!important;transform:translateX(2px)!important;box-shadow:0 4px 13px rgba(126,111,171,.10)!important}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{background:linear-gradient(90deg,rgba(246,202,217,.95),rgba(220,212,247,.88))!important;border-color:rgba(255,255,255,.68)!important;box-shadow:inset 3px 0 #D98AA7,0 5px 15px rgba(126,111,171,.11)!important}
html:has(.dfa-theme-dark) [data-testid="stSidebar"] .stButton>button{color:#F8EFF5!important}html:has(.dfa-theme-dark) [data-testid="stSidebar"] .stButton>button:hover{background:linear-gradient(90deg,rgba(232,163,188,.28),rgba(185,169,240,.24))!important;border-color:rgba(246,235,244,.10)!important}html:has(.dfa-theme-dark) [data-testid="stSidebar"] .stButton>button[kind="primary"]{background:linear-gradient(90deg,rgba(232,163,188,.32),rgba(185,169,240,.27))!important;box-shadow:inset 3px 0 #E8A3BC,0 5px 15px rgba(92,77,126,.22)!important}
[data-testid="stSidebar"] .stButton>button p{font-size:11px!important;font-weight:760!important}

/* Content */
.dfa-page{animation:rise .3s ease both}.dfa-eyebrow{font-size:9px;letter-spacing:1.9px;text-transform:uppercase;color:var(--lav-deep);font-weight:950;margin-top:2px}.dfa-title{font-size:34px;line-height:1.08;color:var(--text);font-weight:950;letter-spacing:-.8px;margin:5px 0 6px}.dfa-desc{color:var(--muted);font-size:13px;line-height:1.6;max-width:760px;margin:0 0 22px}.dfa-section-title{font-size:17px;color:var(--text);font-weight:900;margin:26px 0 12px}
.dfa-hero{min-height:255px;border-radius:24px;padding:30px 32px;color:var(--text);background:radial-gradient(circle at 85% 18%,rgba(207,232,248,.75),transparent 25%),radial-gradient(circle at 12% 90%,rgba(246,202,217,.72),transparent 32%),linear-gradient(135deg,#FFF7EF,#F3EEFC 55%,#EAF6FC);border:1px solid rgba(141,122,207,.18);box-shadow:0 16px 38px var(--shadow)}
html:has(.dfa-theme-dark) .dfa-hero{background:radial-gradient(circle at 85% 18%,rgba(167,211,239,.20),transparent 25%),radial-gradient(circle at 12% 90%,rgba(232,163,188,.18),transparent 32%),linear-gradient(135deg,#453D4F,#494362 55%,#354A56);color:var(--text)}
.dfa-hero h1{font-size:38px;line-height:1.03;margin:8px 0 11px;font-weight:950;letter-spacing:-1px}.dfa-hero p{max-width:650px;font-size:13px;line-height:1.65;color:var(--muted);margin:0}.dfa-card{background:var(--surface);border:1px solid var(--line);border-radius:17px;padding:17px;min-height:128px;box-shadow:0 7px 20px var(--shadow);margin-bottom:12px}.dfa-card h3{color:var(--lav-deep);font-size:15px;margin:8px 0 5px}.dfa-card p{color:var(--muted);font-size:12px;line-height:1.5;margin:0}.dfa-pill{display:inline-block;border-radius:10px;padding:5px 8px;background:linear-gradient(135deg,var(--blush),var(--lav));color:#65567C;font-size:9px;font-weight:850}
[data-testid="stMetric"]{background:var(--surface);border:1px solid var(--line);border-radius:15px;padding:11px;box-shadow:0 6px 16px var(--shadow)}

/* Refined input boxes */
.stButton>button{min-height:40px!important;border-radius:12px!important;border:1px solid var(--line)!important;font-weight:780!important;color:#5F5275!important;background:linear-gradient(135deg,color-mix(in srgb,var(--blush) 24%,var(--surface)),color-mix(in srgb,var(--lav) 24%,var(--surface)))!important;box-shadow:0 5px 14px var(--shadow)!important}.stButton>button:hover{transform:translateY(-1px);box-shadow:0 8px 18px var(--shadow)!important}
[data-baseweb="select"]>div,[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stNumberInput"] input{border-radius:13px!important;border:1px solid rgba(126,111,171,.20)!important;background:linear-gradient(180deg,color-mix(in srgb,var(--surface) 92%,white),color-mix(in srgb,var(--blush) 7%,var(--surface)))!important;color:var(--text)!important;box-shadow:0 3px 10px rgba(126,111,171,.06),inset 0 1px 0 rgba(255,255,255,.75)!important;transition:border-color .18s,box-shadow .18s,background .18s!important}
[data-baseweb="select"]>div:hover,[data-testid="stTextInput"] input:hover,[data-testid="stTextArea"] textarea:hover{border-color:rgba(217,138,167,.55)!important;background:linear-gradient(180deg,var(--surface),color-mix(in srgb,var(--lav) 10%,var(--surface)))!important}
[data-baseweb="select"]>div:focus-within,[data-testid="stTextInput"] input:focus,[data-testid="stTextArea"] textarea:focus{border-color:#B5A3E7!important;box-shadow:0 0 0 3px rgba(220,212,247,.48),0 6px 16px rgba(126,111,171,.08)!important}
[data-testid="stTextArea"] textarea{padding:13px 14px!important;line-height:1.55!important;min-height:110px!important}.stSelectbox label,.stTextInput label,.stTextArea label,.stFileUploader label,.stSlider label,.stMultiSelect label{color:var(--muted)!important;font-weight:750!important;font-size:11px!important}
[data-testid="stFileUploaderDropzone"]{border-radius:15px!important;border:1px dashed rgba(141,122,207,.35)!important;background:linear-gradient(135deg,color-mix(in srgb,var(--blue) 24%,var(--surface)),color-mix(in srgb,var(--lav) 18%,var(--surface)))!important}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{color:var(--text)}[data-testid="stCaptionContainer"]{color:var(--muted)!important}[data-testid="stPopoverBody"]{background:var(--surface)!important;color:var(--text)!important;border:1px solid var(--line)!important}[data-testid="stPopoverBody"] *{color:var(--text)!important}.stTabs [data-baseweb="tab-list"]{gap:6px}.stTabs [data-baseweb="tab"]{color:var(--muted)!important}.stTabs [aria-selected="true"]{color:var(--lav-deep)!important}[data-testid="stAlert"]{border-radius:13px!important}

/* Login */
body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{max-width:1120px!important;padding:34px 28px 50px!important}
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{background:radial-gradient(circle at 8% 12%,rgba(246,202,217,.70),transparent 23%),radial-gradient(circle at 92% 82%,rgba(207,232,248,.72),transparent 27%),radial-gradient(circle at 52% 38%,rgba(220,212,247,.52),transparent 31%),#FFF9F3!important}
.auth-page-marker{display:none}.auth-visual-card,.auth-form-card{min-height:590px;border:1px solid rgba(141,122,207,.18);box-shadow:0 26px 70px rgba(126,111,171,.14);overflow:hidden}.auth-visual-card{border-radius:30px 0 0 30px;padding:50px 48px;background:linear-gradient(145deg,#F8DCE5 0%,#EAE2FA 52%,#DFF1FA 100%);position:relative}.auth-form-card{border-radius:0 30px 30px 0;padding:54px 48px;background:rgba(255,253,249,.96)}
.auth-visual-card:before{content:"";position:absolute;width:310px;height:310px;border-radius:50%;right:-120px;top:-95px;background:rgba(255,255,255,.42);box-shadow:-220px 390px 0 rgba(255,255,255,.23)}.auth-visual-card:after{content:"";position:absolute;width:150px;height:150px;border-radius:38px;left:-55px;bottom:-60px;background:rgba(255,255,255,.24);transform:rotate(24deg)}.auth-visual-card>*{position:relative;z-index:1}.auth-logo-lockup{display:flex;align-items:center;gap:11px}.auth-logo-lockup img{width:48px;height:48px;border-radius:14px;box-shadow:0 9px 22px rgba(126,111,171,.16)}.auth-logo-lockup strong{font-size:16px;color:#403653}.auth-logo-lockup span{display:block;font-size:9px;letter-spacing:1.2px;text-transform:uppercase;color:#7D6B89;margin-top:3px}.auth-kicker{font-size:9px;letter-spacing:1.8px;text-transform:uppercase;color:#A85E7A;font-weight:900;margin-top:66px}.auth-visual-card h1{font-size:48px;line-height:1.02;letter-spacing:-1.7px;margin:8px 0 14px;color:#3C3455}.auth-visual-card p{font-size:13px;line-height:1.75;color:#66657D;max-width:430px}.auth-feature{margin-top:30px;padding:15px 16px;border:1px solid rgba(255,255,255,.62);border-radius:15px;background:rgba(255,255,255,.34);font-size:11px;line-height:1.6;color:#5F5D76}.auth-feature-grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:9px;margin-top:22px}.auth-mini{padding:12px;border-radius:13px;background:rgba(255,255,255,.30);border:1px solid rgba(255,255,255,.55);font-size:10px;color:#5E5872}.auth-mini b{display:block;color:#403653;font-size:11px;margin-bottom:3px}
.auth-form-card .auth-form-title{font-size:31px;font-weight:950;color:var(--text);margin:80px 0 5px}.auth-form-card .auth-form-sub{font-size:12px;color:var(--muted);margin-bottom:24px}.auth-form-card [data-testid="stTextInput"]{margin-bottom:12px}.auth-form-card [data-testid="stTextInput"] input{min-height:48px!important;background:#FFFEFB!important;border-color:rgba(141,122,207,.20)!important}.auth-form-card .stFormSubmitButton button,.auth-form-card .stButton>button{min-height:46px!important;border-radius:13px!important;background:linear-gradient(90deg,#D98AA7,#9C89D8)!important;color:#FFF9F4!important;border:none!important;box-shadow:0 10px 24px rgba(141,122,207,.20)!important}.auth-form-card .stButton>button{margin-top:7px}.auth-hint{margin-top:13px;font-size:10.5px;color:#756A88;background:linear-gradient(90deg,rgba(246,202,217,.30),rgba(220,212,247,.30));border:1px solid var(--line);border-radius:11px;padding:9px 11px}
html:has(.dfa-theme-dark) body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{background:radial-gradient(circle at 8% 12%,rgba(232,163,188,.20),transparent 23%),radial-gradient(circle at 92% 82%,rgba(167,211,239,.18),transparent 27%),#29263B!important}html:has(.dfa-theme-dark) .auth-form-card{background:#353149}.auth-form-card [data-testid="stTextInput"] input{color:#3B3458!important}
@keyframes rise{from{opacity:0;transform:translateY(7px)}to{opacity:1;transform:translateY(0)}}
@media(max-width:900px){[data-testid="stMainBlockContainer"]{padding-left:18px!important;padding-right:18px!important}.dfa-topbar-brand{min-width:0}.dfa-topbar-center{display:none}.auth-shell{grid-template-columns:1fr!important}.auth-visual-card,.auth-form-card{border-radius:24px;min-height:auto}.auth-visual-card{padding:34px}.auth-form-card{padding:34px}.auth-form-card .auth-form-title{margin-top:8px}.auth-feature-grid{grid-template-columns:1fr 1fr}}

/* Final polish: no pure black, compact fixed sidebar, dependable sticky navigation */
[data-testid="stAppViewContainer"],[data-testid="stMainBlockContainer"],[data-testid="stSidebar"]{scroll-behavior:smooth}
[data-testid="stSidebar"]{position:fixed!important;left:0!important;top:0!important;bottom:0!important;width:210px!important;height:100vh!important;z-index:1001!important;overflow-y:auto!important;overflow-x:hidden!important;padding-bottom:18px!important}
[data-testid="stSidebarContent"]{height:100%!important}
[data-testid="stSidebarNav"]{display:none!important}
[data-testid="stSidebarCollapseButton"]{z-index:1004!important}
[data-testid="stSidebar"]>div:first-child{padding:74px 9px 18px!important}
[data-testid="stSidebar"] .stButton>button{font-size:11px!important;letter-spacing:.05px!important}
[data-testid="stMainBlockContainer"]{max-width:1180px!important;padding-left:28px!important;padding-right:28px!important}
.stHorizontalBlock:has(.dfa-topbar-brand){top:0!important;min-height:70px!important;margin-left:-28px!important;margin-right:-28px!important;padding:0 18px!important;border-radius:0 0 18px 18px!important}
.dfa-topbar-brand{gap:11px!important}.dfa-topbar-brand img{width:38px!important;height:38px!important;border-radius:13px!important;box-shadow:0 6px 16px rgba(167,124,203,.18)!important}.dfa-topbar-brand strong{font-size:15px!important}.dfa-topbar-center{padding:8px 18px!important;background:linear-gradient(90deg,rgba(246,202,217,.52),rgba(220,212,247,.52),rgba(207,232,248,.52))!important}

/* Inputs: visibly soft pastel fields, never black */
input,textarea,[data-baseweb="select"]>div,[data-testid="stNumberInput"] input{color:var(--text)!important;background:linear-gradient(180deg,var(--surface),color-mix(in srgb,var(--blush) 10%,var(--surface)))!important}
input::placeholder,textarea::placeholder{color:#A19AAF!important;opacity:1!important}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stNumberInput"] input{min-height:48px!important;border-radius:15px!important;border:1px solid rgba(141,122,207,.22)!important}
[data-testid="stTextArea"] textarea{min-height:128px!important}
[data-baseweb="select"]>div{min-height:48px!important}
[data-testid="stFileUploaderDropzone"]{min-height:112px!important}
[data-testid="stFileUploaderDropzoneInstructions"] *{color:var(--muted)!important}

/* Login: light pastel surface, aligned and airy */
body:has(.auth-page-marker) [data-testid="stHeader"]{display:none!important}
body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{max-width:1120px!important;padding:28px 22px 40px!important}
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{background:radial-gradient(circle at 8% 10%,rgba(246,202,217,.78),transparent 24%),radial-gradient(circle at 94% 85%,rgba(207,232,248,.82),transparent 28%),radial-gradient(circle at 48% 45%,rgba(220,212,247,.66),transparent 34%),#FFF8EF!important}
.auth-shell{display:grid;grid-template-columns:1.08fr .92fr;gap:18px;align-items:stretch;max-width:1040px;margin:18px auto 0}
.auth-visual-card,.auth-form-card{min-height:600px;border-radius:30px!important;overflow:hidden!important;border:1px solid rgba(141,122,207,.18)!important;box-shadow:0 24px 60px rgba(126,111,171,.13)!important}
.auth-visual-card{padding:48px!important;background:linear-gradient(145deg,#F9DCE6 0%,#E9E1F9 54%,#DFF0FA 100%)!important;position:relative}
.auth-form-card{padding:48px 44px!important;background:rgba(255,253,249,.97)!important}
.auth-form-card .auth-form-title{margin:72px 0 7px!important;font-size:34px!important;color:#443B5C!important}
.auth-form-card .auth-form-sub{max-width:360px;line-height:1.6!important}
.auth-form-card [data-testid="stTextInput"] input{background:#FFFDF9!important;color:#443B5C!important}
.auth-form-card .stFormSubmitButton button,.auth-form-card .stButton>button{background:linear-gradient(90deg,#D982A0,#9D89D8,#7FAFD0)!important;color:#FFF9F3!important;border:none!important}
.auth-form-card .stButton>button{box-shadow:0 9px 22px rgba(157,137,216,.18)!important}
.auth-hint{background:linear-gradient(90deg,rgba(246,202,217,.35),rgba(220,212,247,.35),rgba(207,232,248,.35))!important}
.auth-logo-lockup img{background:#FFF8EF!important}
/* Even in dark application mode, login stays plum/pastel rather than black */
html:has(.dfa-theme-dark) body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{background:radial-gradient(circle at 8% 10%,rgba(232,163,188,.34),transparent 24%),radial-gradient(circle at 94% 85%,rgba(167,211,239,.30),transparent 28%),linear-gradient(135deg,#4A4055,#514866 58%,#3E5360)!important}
html:has(.dfa-theme-dark) .auth-form-card{background:#F7F0F4!important}
html:has(.dfa-theme-dark) button,html:has(.dfa-theme-dark) [role="button"]{color:#F4EAF2!important}html:has(.dfa-theme-dark) button p,html:has(.dfa-theme-dark) button span,html:has(.dfa-theme-dark) button div{color:#F4EAF2!important}html:has(.dfa-theme-dark) [data-testid="stPopover"]>button{background:linear-gradient(90deg,#4B415C,#46536A)!important;color:#F6ECF2!important}html:has(.dfa-theme-dark) [data-testid="stPopover"]>button *{color:#F6ECF2!important}html:has(.dfa-theme-dark) [data-testid="stPopoverBody"] button{background:linear-gradient(90deg,#4C4159,#46556B)!important;color:#F6ECF2!important}html:has(.dfa-theme-dark) [data-testid="stPopoverBody"] button *{color:#F6ECF2!important}
html:has(.dfa-theme-dark) .auth-form-card .auth-form-title,html:has(.dfa-theme-dark) .auth-form-card .auth-form-sub,html:has(.dfa-theme-dark) .auth-form-card label{color:#443B5C!important}
html:has(.dfa-theme-dark) .auth-form-card [data-testid="stTextInput"] input{background:#FFFDF9!important;color:#443B5C!important}

/* V4 layout + pastel interaction polish */
.main{margin-left:210px!important;width:calc(100% - 210px)!important}
[data-testid="stAppViewContainer"] .main{margin-left:210px!important;width:calc(100% - 210px)!important}
[data-testid="stMainBlockContainer"]{max-width:1160px!important;margin:0 auto!important}
.stHorizontalBlock:has(.dfa-topbar-brand){position:sticky!important;top:0!important;z-index:1002!important}
[data-testid="stSidebar"]{width:210px!important;min-width:210px!important}
[data-testid="stSidebar"]>div:first-child{padding-top:78px!important}
[data-testid="stSidebarCollapseButton"]{position:fixed!important;left:174px!important;top:12px!important;z-index:1005!important}

/* Never use pure black in interactive controls */
button,[role="button"],input,textarea{color:#4A4263!important}
button p,button span,button div,[role="button"] p,[role="button"] span{color:#4A4263!important}
[data-testid="stPopover"]>button{background:linear-gradient(90deg,#FFF8EF,#F2ECFC)!important;color:#5B4D72!important;border:1px solid rgba(141,122,207,.20)!important}
[data-testid="stPopover"]>button *{color:#5B4D72!important}
[data-testid="stPopoverBody"] button{background:linear-gradient(90deg,#FFF8EF,#F5EAF0)!important;color:#5B4D72!important;border:1px solid rgba(141,122,207,.15)!important}
[data-testid="stPopoverBody"] button:hover{background:linear-gradient(90deg,#F9DCE6,#E9E1F9,#DFF0FA)!important;color:#4A4263!important}

/* Login V4: airy, aligned, fully pastel */
body:has(.auth-page-marker) .main{margin-left:0!important;width:100%!important}
body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{max-width:1080px!important;margin:0 auto!important;padding:34px 26px 52px!important}
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{background:radial-gradient(circle at 7% 10%,rgba(246,202,217,.78),transparent 25%),radial-gradient(circle at 93% 88%,rgba(207,232,248,.82),transparent 28%),radial-gradient(circle at 50% 45%,rgba(220,212,247,.62),transparent 34%),#FFF8EF!important}
.auth-shell{grid-template-columns:minmax(0,1.04fr) minmax(360px,.86fr)!important;gap:22px!important;max-width:1010px!important;margin:26px auto 0!important}
.auth-visual-card,.auth-form-card{min-height:620px!important}
.auth-visual-card{padding:54px!important;border-radius:34px!important;background:linear-gradient(145deg,#F9DCE6 0%,#E9E1F9 55%,#DFF0FA 100%)!important}
.auth-form-card{padding:50px 46px!important;border-radius:34px!important;background:rgba(255,253,249,.98)!important}
.auth-form-card .auth-form-title{margin:82px 0 8px!important;font-size:35px!important;letter-spacing:-.7px!important;color:#514765!important}
.auth-form-card .auth-form-sub{font-size:12px!important;line-height:1.7!important;color:#7A718B!important;margin-bottom:24px!important}
.auth-form-card label{color:#6C627D!important}
.auth-form-card [data-testid="stTextInput"] input{background:#FFFBF5!important;color:#514765!important;border-color:rgba(141,122,207,.22)!important}
.auth-form-card [data-testid="stTextInput"] input::placeholder{color:#A49BAA!important}
.auth-form-card .stFormSubmitButton button{background:linear-gradient(90deg,#D982A0,#9D89D8,#7FAFD0)!important;color:#FFF8F3!important;border:0!important}
.auth-form-card .stFormSubmitButton button *{color:#FFF8F3!important}
.auth-form-card #guest_login button,.auth-form-card .stButton>button{background:linear-gradient(90deg,#FFF1F5,#F0EBFB,#EAF6FB)!important;color:#5A4D70!important;border:1px solid rgba(141,122,207,.20)!important;box-shadow:0 8px 18px rgba(126,111,171,.08)!important}
.auth-form-card #guest_login button *,.auth-form-card .stButton>button *{color:#5A4D70!important}
.auth-form-card .stButton>button:hover{background:linear-gradient(90deg,#F8DCE6,#E9E1F9,#DFF0FA)!important;color:#4F4366!important}
.auth-form-card .stButton>button:hover *{color:#4F4366!important}
.auth-hint{color:#746B81!important;background:linear-gradient(90deg,rgba(246,202,217,.34),rgba(220,212,247,.34),rgba(207,232,248,.34))!important}
.auth-hint b{color:#685A7C!important}
.auth-logo-lockup strong{color:#443A59!important}
.auth-logo-lockup span{color:#7D6B89!important}
.auth-visual-card h1{color:#443A59!important}
.auth-visual-card p,.auth-feature,.auth-mini{color:#655E76!important}
.auth-mini b,.auth-feature b{color:#4E4563!important}
html:has(.dfa-theme-dark) body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{background:radial-gradient(circle at 7% 10%,rgba(232,163,188,.28),transparent 25%),radial-gradient(circle at 93% 88%,rgba(167,211,239,.25),transparent 28%),linear-gradient(135deg,#4A4055,#514866 58%,#3E5360)!important}
html:has(.dfa-theme-dark) .auth-form-card{background:#F7F0F4!important}

</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# Final layout/login polish: reserve the sidebar lane so pages never sit underneath it.
FINAL_CSS = """
<style>
/* Sidebar is a slim fixed rail; the content column always reserves its width. */
[data-testid="stSidebar"]{
  width:220px!important;
  min-width:220px!important;
  max-width:220px!important;
  position:fixed!important;
  inset:0 auto 0 0!important;
  height:100vh!important;
  z-index:1000!important;
  overflow-y:auto!important;
  overflow-x:hidden!important;
}
[data-testid="stSidebar"]>div:first-child{padding:76px 10px 22px!important}
[data-testid="stAppViewContainer"] .main{
  margin-left:220px!important;
  width:calc(100% - 220px)!important;
  min-width:0!important;
}
[data-testid="stMainBlockContainer"]{
  width:100%!important;
  max-width:1180px!important;
  margin:0 auto!important;
  padding-left:30px!important;
  padding-right:30px!important;
}
.stHorizontalBlock:has(.dfa-topbar-brand){
  position:sticky!important;
  top:0!important;
  z-index:900!important;
  width:calc(100% + 60px)!important;
  margin-left:-30px!important;
  margin-right:-30px!important;
  padding:0 22px!important;
  min-height:70px!important;
}
[data-testid="stSidebarCollapseButton"]{position:fixed!important;left:185px!important;top:14px!important;z-index:1100!important}

/* Never render black-looking surfaces. */
[data-testid="stSidebar"],
[data-testid="stSidebar"] button,
[data-testid="stPopoverBody"],
[data-testid="stPopoverBody"] button,
[data-testid="stPopover"]>button,
.stButton>button,
.stFormSubmitButton>button,
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input,
[data-baseweb="select"]>div,
[data-testid="stFileUploaderDropzone"]{
  background-color:var(--surface)!important;
}

/* Cleaner sidebar navigation: icon pill + roomy label, no visual clutter. */
[data-testid="stSidebar"] .stButton>button{
  min-height:39px!important;
  height:39px!important;
  padding:7px 11px!important;
  border-radius:13px!important;
  margin:3px 0!important;
  font-size:11px!important;
  font-weight:800!important;
  background:rgba(255,255,255,.26)!important;
  border:1px solid rgba(255,255,255,.28)!important;
  box-shadow:none!important;
}
[data-testid="stSidebar"] .stButton>button:hover{
  background:linear-gradient(90deg,#F7D9E4,#E9E1F8,#DDEFF8)!important;
  border-color:rgba(255,255,255,.78)!important;
  transform:translateX(3px)!important;
}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{
  background:linear-gradient(90deg,#F2C9D8,#DDD4F5,#D0E9F6)!important;
  border-color:rgba(255,255,255,.82)!important;
  box-shadow:0 6px 16px rgba(126,111,171,.12),inset 3px 0 #D982A0!important;
}

/* Login: balanced editorial composition, no dark/black cards. */
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{
  background:
    radial-gradient(circle at 8% 12%,rgba(246,202,217,.78),transparent 24%),
    radial-gradient(circle at 92% 82%,rgba(207,232,248,.82),transparent 27%),
    radial-gradient(circle at 52% 40%,rgba(220,212,247,.68),transparent 33%),
    #FFF8EF!important;
}
body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{
  max-width:1080px!important;
  padding:42px 28px 56px!important;
}
.auth-shell{max-width:1000px!important;margin:0 auto!important;grid-template-columns:minmax(0,1.12fr) minmax(350px,.88fr)!important;gap:20px!important}
.auth-visual-card,.auth-form-card{min-height:610px!important;border-radius:30px!important}
.auth-visual-card{
  padding:52px!important;
  background:linear-gradient(145deg,#F8D9E5 0%,#E9E0F8 53%,#DDEFF8 100%)!important;
  box-shadow:0 24px 58px rgba(126,111,171,.13)!important;
}
.auth-form-card{
  padding:44px 42px!important;
  background:linear-gradient(180deg,#FFFDF9 0%,#FFF8F2 100%)!important;
  box-shadow:0 24px 58px rgba(126,111,171,.12)!important;
}
.auth-form-card .auth-form-title{margin:66px 0 8px!important;font-size:34px!important;line-height:1.1!important;color:#4D435F!important}
.auth-form-card .auth-form-sub{color:#7C728B!important;line-height:1.7!important}
.auth-form-card [data-testid="stTextInput"] input{background:#FFF9F2!important;color:#4D435F!important;min-height:50px!important;border:1px solid rgba(141,122,207,.20)!important}
.auth-form-card .stFormSubmitButton button{background:linear-gradient(90deg,#D982A0,#A28BD8,#7FB1D1)!important;color:#FFF9F3!important;border:0!important}
.auth-form-card .stFormSubmitButton button *{color:#FFF9F3!important}
.auth-form-card .stButton>button{background:linear-gradient(90deg,#FFF0F5,#F0EAFB,#EAF6FB)!important;color:#5A4D70!important;border:1px solid rgba(141,122,207,.18)!important}
.auth-form-card .stButton>button *{color:#5A4D70!important}
.auth-hint{background:linear-gradient(90deg,#FBE7EE,#EEE8FA,#E6F3FA)!important;color:#746A81!important}
.auth-logo-lockup img{box-shadow:0 8px 20px rgba(126,111,171,.14)!important}

/* Dark mode remains colourful/plum; login controls stay pastel rather than black. */
html:has(.dfa-theme-dark) body:not(:has(.auth-page-marker)) [data-testid="stAppViewContainer"]{background:var(--bg)!important}
html:has(.dfa-theme-dark) body:has(.auth-page-marker) .auth-form-card{background:linear-gradient(180deg,#FFF9F4,#F8EEF3)!important}
html:has(.dfa-theme-dark) body:has(.auth-page-marker) .auth-form-card *{color:#514765!important}
html:has(.dfa-theme-dark) body:has(.auth-page-marker) .auth-form-card .stFormSubmitButton button *{color:#FFF9F3!important}

@media(max-width:1050px){
  [data-testid="stSidebar"]{width:205px!important;min-width:205px!important;max-width:205px!important}
  [data-testid="stAppViewContainer"] .main{margin-left:205px!important;width:calc(100% - 205px)!important}
  [data-testid="stMainBlockContainer"]{padding-left:22px!important;padding-right:22px!important}
  .stHorizontalBlock:has(.dfa-topbar-brand){width:calc(100% + 44px)!important;margin-left:-22px!important;margin-right:-22px!important}
  [data-testid="stSidebarCollapseButton"]{left:170px!important}
}
@media(max-width:800px){
  [data-testid="stSidebar"]{width:190px!important;min-width:190px!important;max-width:190px!important}
  [data-testid="stAppViewContainer"] .main{margin-left:190px!important;width:calc(100% - 190px)!important}
  .auth-shell{grid-template-columns:1fr!important}
  .auth-visual-card,.auth-form-card{min-height:auto!important}
  .auth-form-card .auth-form-title{margin-top:18px!important}
}

/* ===== 2026 REDESIGN OVERRIDES ===== */
.auth-shell{display:grid!important;grid-template-columns:1.15fr .85fr;gap:22px;max-width:1040px;margin:28px auto 0;position:relative}
body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{max-width:1160px!important;padding:22px 26px 46px!important}
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{background:#F7F3FA!important;overflow:hidden!important}
body:has(.auth-page-marker):before{content:"";position:fixed;inset:0;pointer-events:none;background:radial-gradient(circle at 10% 12%,rgba(235,180,211,.34),transparent 24%),radial-gradient(circle at 90% 18%,rgba(176,201,244,.34),transparent 25%),radial-gradient(circle at 55% 100%,rgba(213,190,239,.26),transparent 28%);z-index:0}
.auth-visual-card,.auth-form-card{min-height:610px!important;border:1px solid rgba(104,80,135,.12)!important;box-shadow:0 28px 80px rgba(88,64,119,.13)!important}
.auth-visual-card{border-radius:34px!important;padding:42px!important;background:linear-gradient(150deg,#F5D9E8 0%,#E6DFF7 46%,#DCEAF8 100%)!important;position:relative!important;overflow:hidden!important}
.auth-visual-card:before{width:430px!important;height:430px!important;right:-190px!important;top:-170px!important;background:rgba(255,255,255,.34)!important;box-shadow:-300px 470px 0 rgba(255,255,255,.18)!important}
.auth-visual-card:after{width:210px!important;height:210px!important;left:-90px!important;bottom:-100px!important;border-radius:50%!important;background:rgba(255,255,255,.22)!important}
.auth-logo-lockup img{width:46px!important;height:46px!important;border-radius:15px!important}
.auth-kicker{margin-top:78px!important;color:#8B5477!important;font-size:10px!important;letter-spacing:2.2px!important}
.auth-visual-card h1{font-size:52px!important;line-height:.98!important;letter-spacing:-2.4px!important;margin:12px 0 17px!important;color:#30283F!important}
.auth-visual-card p{font-size:13px!important;max-width:410px!important;color:#625A70!important}
.auth-feature{margin-top:28px!important;padding:17px 18px!important;border-radius:18px!important;background:rgba(255,255,255,.34)!important;backdrop-filter:blur(8px);font-size:11px!important;color:#554D66!important}
.auth-feature-grid{grid-template-columns:repeat(3,1fr)!important;gap:10px!important;margin-top:13px!important}
.auth-mini{padding:13px!important;border-radius:16px!important;background:rgba(255,255,255,.28)!important;color:#5D5670!important}
.auth-form-card{border-radius:34px!important;padding:42px!important;background:rgba(255,252,248,.96)!important;display:flex!important;flex-direction:column!important;justify-content:center!important}
.auth-form-card .auth-form-title{font-size:38px!important;line-height:1!important;letter-spacing:-1.4px!important;margin:0 0 8px!important;color:#332B43!important}
.auth-form-card .auth-form-sub{font-size:12px!important;line-height:1.65!important;margin-bottom:25px!important;color:#777087!important}
.auth-form-card [data-testid="stTextInput"]{margin-bottom:14px!important}
.auth-form-card [data-testid="stTextInput"] input{min-height:52px!important;border-radius:15px!important;background:#FFFDFB!important;color:#3C3448!important}
.auth-form-card .stFormSubmitButton button{min-height:50px!important;border-radius:15px!important;background:linear-gradient(110deg,#B9789B,#8E7ACB,#6D9FC4)!important;color:white!important;border:0!important;box-shadow:0 13px 26px rgba(126,103,166,.22)!important}
.auth-demo{margin-top:16px;padding:10px 12px;border:1px solid rgba(141,122,207,.14);border-radius:12px;background:rgba(236,228,246,.42);font-size:10px;color:#746B80;text-align:center}
/* fixed sidebar + sticky nav */
[data-testid="stSidebar"]{position:fixed!important;left:0!important;top:0!important;bottom:0!important;height:100vh!important;width:214px!important;z-index:2000!important;overflow-y:auto!important;overflow-x:hidden!important}
[data-testid="stSidebar"]>div:first-child{height:100%!important;padding:78px 10px 20px!important}
[data-testid="stAppViewContainer"] .main{margin-left:214px!important;width:calc(100% - 214px)!important}
.stHorizontalBlock:has(.dfa-topbar-brand){position:sticky!important;top:0!important;z-index:1999!important;min-height:68px!important;background:rgba(255,253,249,.88)!important;backdrop-filter:blur(20px)!important;-webkit-backdrop-filter:blur(20px)!important;border-bottom:1px solid var(--line)!important}
/* navbar Library action */
.dfa-nav-library{display:flex;align-items:center;justify-content:center}
.dfa-nav-library button{font-size:11px!important;font-weight:850!important;border-radius:12px!important;min-height:36px!important;padding:4px 12px!important}
/* sidebar only Studio + Analysis */
.side-label{margin-top:16px!important}
@media(max-width:900px){.auth-shell{grid-template-columns:1fr!important}.auth-visual-card{min-height:440px!important}.auth-form-card{min-height:480px!important}.auth-visual-card h1{font-size:42px!important}.auth-feature-grid{grid-template-columns:1fr 1fr!important}}
@media(max-width:800px){[data-testid="stSidebar"]{width:190px!important}.stHorizontalBlock:has(.dfa-topbar-brand){margin-left:0!important}.auth-shell{margin-top:8px!important}.auth-visual-card,.auth-form-card{padding:30px!important;border-radius:26px!important}}
/* Final 2026.2 layout/login fixes */
.auth-shell{display:grid!important;grid-template-columns:minmax(0,1.18fr) minmax(360px,.82fr)!important;gap:24px!important;max-width:1080px!important;margin:34px auto 0!important}
body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{max-width:1160px!important;padding:28px 30px 58px!important}
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{background:#F5F1F8!important}
.auth-new-visual{min-height:650px!important;padding:34px!important;border-radius:38px!important;background:linear-gradient(145deg,#EFD5E6 0%,#DCD8F2 48%,#D7E9F3 100%)!important;position:relative!important;overflow:hidden!important}
.auth-new-visual:before{content:"";position:absolute;width:520px;height:520px;border-radius:50%;right:-250px;top:-250px;border:1px solid rgba(255,255,255,.55);box-shadow:0 0 0 70px rgba(255,255,255,.10),0 0 0 140px rgba(255,255,255,.06)}
.auth-brand-new{display:flex;align-items:center;gap:11px;position:relative;z-index:2}.auth-brand-new img{width:44px;height:44px;border-radius:14px;box-shadow:0 10px 24px rgba(85,66,110,.15)}.auth-brand-new strong{display:block;font-size:13px;letter-spacing:1.4px;color:#3E334D}.auth-brand-new span{display:block;font-size:8px;letter-spacing:1.8px;color:#77647D;font-weight:800;margin-top:3px}
.auth-new-copy{position:relative;z-index:2;margin-top:116px}.auth-new-copy .auth-kicker{margin:0 0 12px!important;font-size:9px!important;letter-spacing:2.5px!important;color:#86536F!important}.auth-new-copy h1{font-size:57px!important;line-height:.96!important;letter-spacing:-3px!important;margin:0 0 18px!important;color:#2F263A!important}.auth-new-copy h1 em{font-style:normal;background:linear-gradient(90deg,#9B5E7E,#7568A9,#5C8DAF);-webkit-background-clip:text;background-clip:text;color:transparent}.auth-new-copy p{max-width:475px!important;font-size:13px!important;line-height:1.75!important;color:#625A6D!important}
.auth-visual-stack{display:flex;gap:10px;position:absolute;left:34px;right:34px;bottom:70px;z-index:2}.auth-stack-card{flex:1;padding:13px 14px;border:1px solid rgba(255,255,255,.55);border-radius:18px;background:rgba(255,255,255,.30);backdrop-filter:blur(10px);box-shadow:0 12px 25px rgba(94,72,120,.08)}.auth-stack-card span{font-size:8px;letter-spacing:1px;color:#8C6B83;font-weight:900}.auth-stack-card b{display:block;font-size:13px;color:#46394F;margin:4px 0}.auth-stack-card small{font-size:9px;color:#71687A}.auth-bottom-note{position:absolute;left:34px;bottom:26px;font-size:9px;letter-spacing:1.1px;color:#75687B;font-weight:800;z-index:2}.auth-orbit{position:absolute;border-radius:50%;border:1px solid rgba(255,255,255,.45);z-index:1}.orbit-one{width:300px;height:300px;right:-100px;top:70px}.orbit-two{width:180px;height:180px;right:20px;top:130px}
.auth-new-form{min-height:650px!important;border-radius:38px!important;padding:48px 42px!important;background:rgba(255,253,250,.96)!important;box-shadow:0 28px 80px rgba(88,64,119,.12)!important;display:flex!important;flex-direction:column!important;justify-content:center!important}.auth-form-mark{width:42px;height:42px;border-radius:14px;background:linear-gradient(135deg,#F1D6E4,#DED8F4);display:flex;align-items:center;justify-content:center;color:#775C82;font-size:19px;margin-bottom:22px}.auth-new-form .auth-form-title{font-size:40px!important;letter-spacing:-1.8px!important;color:#332B3E!important;margin:0 0 9px!important}.auth-new-form .auth-form-sub{font-size:12px!important;line-height:1.7!important;color:#7B7284!important;margin-bottom:25px!important}.auth-new-form [data-testid="stTextInput"]{margin-bottom:12px!important}.auth-new-form [data-testid="stTextInput"] input{min-height:52px!important;border-radius:15px!important;background:#FCF9F5!important;border:1px solid rgba(120,101,145,.18)!important}.auth-new-form .stFormSubmitButton button{min-height:51px!important;border-radius:15px!important;background:linear-gradient(105deg,#A95F83,#7E70B2,#6397B6)!important;color:#fff!important;border:0!important}.auth-new-form .stFormSubmitButton button *{color:#fff!important}.auth-divider{display:flex;align-items:center;gap:10px;margin:18px 0 13px;color:#AAA0AD;font-size:10px}.auth-divider:before,.auth-divider:after{content:"";height:1px;background:rgba(120,101,145,.15);flex:1}.auth-new-form .stButton>button{min-height:47px!important;border-radius:14px!important;background:#F8F2F8!important;color:#5B4D69!important;border:1px solid rgba(120,101,145,.15)!important}.auth-new-form .stButton>button *{color:#5B4D69!important}.auth-demo{margin-top:15px!important}.auth-privacy{text-align:center;font-size:9px;color:#9A91A0;margin-top:17px}
/* Sidebar + content never overlap: reserve the rail in the actual main block and keep nav inside it. */
[data-testid="stSidebar"]{width:230px!important;min-width:230px!important;max-width:230px!important;position:fixed!important;left:0!important;top:0!important;bottom:0!important;height:100vh!important;z-index:10000!important;overflow-y:auto!important}
[data-testid="stSidebar"]>div:first-child{padding:82px 11px 24px!important}
[data-testid="stAppViewContainer"] .main{margin-left:230px!important;width:calc(100% - 230px)!important;min-width:0!important}
[data-testid="stMainBlockContainer"]{max-width:none!important;width:100%!important;padding-left:34px!important;padding-right:34px!important}
.stHorizontalBlock:has(.dfa-topbar-brand){position:sticky!important;top:0!important;z-index:9000!important;width:calc(100% + 68px)!important;margin-left:-34px!important;margin-right:-34px!important;padding:0 28px!important;min-height:72px!important;background:rgba(255,253,249,.94)!important;backdrop-filter:blur(18px)!important;border-bottom:1px solid var(--line)!important;box-shadow:0 5px 22px rgba(88,64,119,.06)!important}
.library-pop-title{font-size:9px;letter-spacing:1.7px;font-weight:900;color:#8C7185;margin:2px 3px 9px}.stPopover button{min-height:38px!important}
@media(max-width:850px){[data-testid="stSidebar"]{width:195px!important;min-width:195px!important;max-width:195px!important}[data-testid="stAppViewContainer"] .main{margin-left:195px!important;width:calc(100% - 195px)!important}.auth-shell{grid-template-columns:1fr!important}.auth-new-visual,.auth-new-form{min-height:580px!important}.auth-new-copy{margin-top:90px!important}.auth-new-copy h1{font-size:46px!important}.auth-visual-stack{position:relative;left:auto;right:auto;bottom:auto;margin-top:45px}.stHorizontalBlock:has(.dfa-topbar-brand){width:calc(100% + 40px)!important;margin-left:-20px!important;margin-right:-20px!important;padding:0 15px!important}}


/* ===== FINAL CLEAN ALIGNMENT + NEW LOGIN ===== */
:root{
 --rail:218px;
 --nav-h:70px;
}
[data-testid="stSidebar"]{
 width:var(--rail)!important;min-width:var(--rail)!important;max-width:var(--rail)!important;
 position:fixed!important;left:0!important;top:0!important;bottom:0!important;height:100vh!important;
 z-index:5000!important;overflow-y:auto!important;
}
[data-testid="stSidebar"]>div:first-child{padding:82px 10px 24px!important}
[data-testid="stAppViewContainer"] .main{
 margin-left:var(--rail)!important;width:calc(100% - var(--rail))!important;min-width:0!important;
}
[data-testid="stMainBlockContainer"]{
 width:100%!important;max-width:1240px!important;margin:0 auto!important;
 padding:0 34px 54px!important;
}
.stHorizontalBlock:has(.dfa-topbar-brand){
 position:sticky!important;top:0!important;z-index:4500!important;
 width:calc(100% + 68px)!important;margin-left:-34px!important;margin-right:-34px!important;
 min-height:var(--nav-h)!important;padding:0 26px!important;
 background:rgba(255,253,249,.96)!important;
 border-bottom:1px solid rgba(126,111,171,.14)!important;
 box-shadow:0 4px 20px rgba(90,70,120,.06)!important;
 backdrop-filter:blur(18px)!important;
}
.dfa-topbar-brand{height:70px!important;padding:0!important}
.dfa-topbar-brand strong{font-size:14px!important}
.dfa-topbar-brand span{font-size:8px!important}

/* Top navigation is evenly aligned; no current-page pill. */
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button,
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button{
 min-height:38px!important;height:38px!important;padding:4px 9px!important;
 border-radius:11px!important;font-size:10px!important;font-weight:820!important;
 background:transparent!important;border:1px solid transparent!important;
 box-shadow:none!important;white-space:nowrap!important;
}
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button:hover,
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button:hover{
 background:linear-gradient(90deg,#F8E3EB,#EEE8FA,#E8F4F8)!important;
 border-color:rgba(126,111,171,.12)!important;
 transform:none!important;
}
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button{
 background:linear-gradient(135deg,#F7E8EF,#EEE9F8)!important;
 border:1px solid rgba(126,111,171,.14)!important;
}
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stHorizontalBlock"]{gap:6px!important}

/* Remove any old current-page center element if it exists. */
.dfa-topbar-center{display:none!important}

/* New login: completely different airy gallery-style composition. */
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{
 background:#F4F0F7!important;
 overflow:hidden!important;
}
body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{
 max-width:1180px!important;padding:34px 30px 42px!important;margin:0 auto!important;
}
body:has(.auth-page-marker) .auth-v2{
 display:block!important;position:relative!important;z-index:2!important;
}
body:has(.auth-page-marker) [data-testid="stAppViewContainer"] .main{
 margin-left:0!important;width:100%!important;
}
.login-art,.login-panel{
 min-height:650px!important;border-radius:36px!important;
 border:1px solid rgba(105,84,130,.12)!important;
 box-shadow:0 24px 70px rgba(89,68,119,.11)!important;
}
.login-art{
 position:relative!important;overflow:hidden!important;padding:42px!important;
 background:
  linear-gradient(145deg,rgba(255,255,255,.30),rgba(255,255,255,.08)),
  linear-gradient(135deg,#F0D5E5 0%,#DDD9F1 48%,#D7EAF3 100%)!important;
}
.login-grid{
 position:absolute;inset:0;opacity:.25;
 background-image:linear-gradient(rgba(91,72,116,.08) 1px,transparent 1px),linear-gradient(90deg,rgba(91,72,116,.08) 1px,transparent 1px);
 background-size:34px 34px;
 mask-image:linear-gradient(to bottom,black,transparent 78%);
}
.login-orb{position:absolute;border-radius:50%;border:1px solid rgba(255,255,255,.60);pointer-events:none}
.orb-a{width:470px;height:470px;right:-260px;top:-210px;box-shadow:0 0 0 55px rgba(255,255,255,.10),0 0 0 110px rgba(255,255,255,.06)}
.orb-b{width:240px;height:240px;left:-130px;bottom:-120px;background:rgba(255,255,255,.13)}
.login-brand{position:relative;display:flex;align-items:center;gap:11px;z-index:2}
.login-brand img{width:44px;height:44px;border-radius:14px;box-shadow:0 8px 22px rgba(73,55,94,.13)}
.login-brand b{display:block;color:#3B3047;font-size:13px;letter-spacing:1.5px}
.login-brand span{display:block;color:#79677E;font-size:8px;letter-spacing:1.8px;font-weight:800;margin-top:3px}
.login-copy{position:relative;z-index:2;margin-top:112px}
.login-overline{font-size:9px;letter-spacing:2.4px;color:#8B5875;font-weight:900;margin-bottom:12px}
.login-copy h1{font-size:58px;line-height:.94;letter-spacing:-3px;color:#30283B;margin:0 0 18px;font-weight:950}
.login-copy h1 span{
 background:linear-gradient(90deg,#9A5E7D,#7567A7,#5E8CAB);
 -webkit-background-clip:text;background-clip:text;color:transparent;
}
.login-copy p{max-width:455px;color:#665E70;font-size:13px;line-height:1.75;margin:0}
.login-path{
 position:absolute;left:42px;right:42px;bottom:62px;z-index:2;
 display:grid;grid-template-columns:1fr 28px 1fr 28px 1fr;align-items:center;
}
.login-path>div{padding:14px 15px;border:1px solid rgba(255,255,255,.55);border-radius:17px;background:rgba(255,255,255,.27);backdrop-filter:blur(9px)}
.login-path small{display:block;color:#916E85;font-size:8px;letter-spacing:1px;font-weight:900}
.login-path b{display:block;color:#46394F;font-size:13px;margin:3px 0}
.login-path span{color:#766C7D;font-size:9px}
.login-path i{height:1px;background:rgba(100,77,119,.18)}
.login-foot{position:absolute;left:42px;bottom:27px;color:#7C6D80;font-size:9px;letter-spacing:1px;font-weight:800;z-index:2}
.login-panel{
 background:rgba(255,253,250,.98)!important;padding:52px 46px!important;
 display:flex!important;flex-direction:column!important;justify-content:center!important;
}
.login-symbol{
 width:43px;height:43px;border-radius:14px;display:flex;align-items:center;justify-content:center;
 background:linear-gradient(135deg,#F2D9E7,#DED9F3);color:#765C83;font-size:18px;margin-bottom:23px;
}
.login-welcome{font-size:39px;line-height:1.02;letter-spacing:-1.7px;font-weight:950;color:#30283A}
.login-welcome span{color:#8068A5}
.login-subtitle{font-size:12px;line-height:1.65;color:#7C7385;margin:10px 0 25px;max-width:330px}
.login-panel [data-testid="stTextInput"]{margin-bottom:13px!important}
.login-panel [data-testid="stTextInput"] input{
 min-height:51px!important;border-radius:14px!important;background:#FCF9F5!important;
 border:1px solid rgba(115,94,139,.17)!important;color:#3C3445!important;
}
.login-panel .stFormSubmitButton button{
 min-height:50px!important;border-radius:14px!important;
 background:linear-gradient(105deg,#A65F82,#7E70B0,#6498B8)!important;
 color:#fff!important;border:0!important;box-shadow:0 12px 24px rgba(119,95,151,.18)!important;
}
.login-panel .stFormSubmitButton button *{color:#fff!important}
.login-divider{display:flex;align-items:center;gap:10px;color:#AAA1AD;font-size:9px;margin:18px 0 13px}
.login-divider:before,.login-divider:after{content:"";height:1px;background:rgba(115,94,139,.14);flex:1}
.login-panel .stButton>button{
 min-height:47px!important;border-radius:14px!important;background:#F7F1F8!important;
 border:1px solid rgba(115,94,139,.14)!important;color:#5B4E68!important;
 box-shadow:none!important;
}
.login-panel .stButton>button *{color:#5B4E68!important}
.login-panel .stButton>button:hover{background:#F0E6F2!important;transform:none!important}
.login-demo{margin-top:16px;padding:9px 10px;border-radius:11px;text-align:center;background:#F4EFF7;color:#817789;font-size:9px}
.login-demo b{color:#675A74}.login-demo span{margin:0 5px;color:#B3A7B5}
.login-note{text-align:center;color:#A099A6;font-size:9px;margin-top:14px}

@media(max-width:1100px){
 :root{--rail:205px}
 [data-testid="stSidebar"]{width:205px!important;min-width:205px!important;max-width:205px!important}
 [data-testid="stAppViewContainer"] .main{margin-left:205px!important;width:calc(100% - 205px)!important}
 .stHorizontalBlock:has(.dfa-topbar-brand){width:calc(100% + 44px)!important;margin-left:-22px!important;margin-right:-22px!important;padding:0 17px!important}
 [data-testid="stMainBlockContainer"]{padding-left:22px!important;padding-right:22px!important}
 .login-copy h1{font-size:50px}
 .login-panel{padding:42px 34px!important}
}
@media(max-width:850px){
 .stHorizontalBlock:has(.dfa-topbar-brand){overflow-x:auto!important}
 .stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button{font-size:9px!important;padding:4px 6px!important}
 .login-art,.login-panel{min-height:560px!important}
 .login-copy{margin-top:80px}
 .login-copy h1{font-size:44px}
 .login-path{position:relative;left:auto;right:auto;bottom:auto;margin-top:45px;grid-template-columns:1fr;gap:8px}
 .login-path i{display:none}
}
@media(max-width:650px){
 body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{padding:16px!important}
 .login-art,.login-panel{border-radius:26px!important}
 .login-art{padding:30px!important}
 .login-panel{padding:32px 26px!important}
 .login-copy{margin-top:65px}
 .login-copy h1{font-size:40px}
}


/* ===== FINAL USER REQUEST: REFERENCE LOGIN + TRUE FIXED APP SHELL ===== */
:root{--rail:228px;--nav-h:72px}
[data-testid="stSidebar"]{position:fixed!important;left:0!important;top:0!important;bottom:0!important;width:var(--rail)!important;min-width:var(--rail)!important;max-width:var(--rail)!important;height:100vh!important;z-index:50000!important;overflow-y:auto!important;overflow-x:hidden!important}
[data-testid="stSidebar"]>div:first-child{padding:84px 12px 28px!important}
[data-testid="stSidebarCollapseButton"],button[aria-label="Collapse sidebar"],button[aria-label="Expand sidebar"]{display:none!important}
[data-testid="stAppViewContainer"] .main{margin-left:var(--rail)!important;width:calc(100% - var(--rail))!important;min-width:0!important}
[data-testid="stMainBlockContainer"]{width:100%!important;max-width:1320px!important;margin:0 auto!important;padding:0 34px 58px!important}
.stHorizontalBlock:has(.dfa-topbar-brand){position:sticky!important;top:0!important;z-index:40000!important;width:calc(100% + 68px)!important;margin-left:-34px!important;margin-right:-34px!important;min-height:var(--nav-h)!important;padding:0 26px!important;background:rgba(255,253,249,.96)!important;border-bottom:1px solid rgba(126,111,171,.14)!important;box-shadow:0 5px 22px rgba(90,70,120,.07)!important;backdrop-filter:blur(20px)!important;-webkit-backdrop-filter:blur(20px)!important}
.dfa-topbar-brand{height:72px!important;padding:0!important;align-items:center!important}.dfa-topbar-brand img{width:38px!important;height:38px!important}
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button,.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button{min-height:40px!important;height:40px!important;border-radius:12px!important;padding:5px 11px!important;font-size:10px!important;font-weight:850!important;white-space:nowrap!important;background:transparent!important;border:1px solid transparent!important;box-shadow:none!important;color:var(--text)!important}
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button:hover,.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button:hover{background:linear-gradient(90deg,#F8E3EB,#EEE8FA,#E8F4F8)!important;border-color:rgba(126,111,171,.12)!important;transform:none!important}
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button{background:linear-gradient(135deg,#F7E8EF,#EEE9F8)!important;border-color:rgba(126,111,171,.14)!important}.dfa-topbar-center{display:none!important}
.library-pop-title{font-size:9px;letter-spacing:1.7px;font-weight:900;color:#8C7185;margin:2px 3px 9px}
[data-testid="stMainBlockContainer"] > div{max-width:100%!important}.dfa-animate{animation:rise .22s ease-out both}.dfa-title{max-width:900px!important;margin-left:0!important}.dfa-desc{max-width:760px!important}[data-testid="stHorizontalBlock"]{align-items:stretch!important}[data-testid="stMetric"]{min-height:108px!important}[data-testid="stDataFrame"]{width:100%!important}
body:has(.auth-page-marker) [data-testid="stSidebar"],body:has(.auth-page-marker) .stHorizontalBlock:has(.dfa-topbar-brand){display:none!important}body:has(.auth-page-marker) [data-testid="stAppViewContainer"] .main{margin-left:0!important;width:100%!important}body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{max-width:1400px!important;width:100%!important;padding:0 34px 34px!important;margin:0 auto!important}body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{min-height:100vh!important;overflow:hidden!important;background:linear-gradient(145deg,#9FC8F4 0%,#AABCF0 38%,#C8B6F2 70%,#E2A7E8 100%)!important}
.login-reference{min-height:100vh;position:relative;padding:30px 0 18px;overflow:hidden}.login-reference:before{content:"";position:fixed;inset:0;pointer-events:none;background:radial-gradient(circle at 14% 28%,rgba(255,255,255,.24),transparent 20%),radial-gradient(circle at 77% 45%,rgba(255,255,255,.18),transparent 24%),radial-gradient(circle at 43% 90%,rgba(255,190,235,.20),transparent 28%)}
.login-reference-header{position:relative;z-index:10;display:flex;align-items:center;justify-content:space-between;margin:0 18px 8px}.login-reference-brand{display:flex;align-items:center;gap:12px}.login-reference-brand img{width:50px;height:50px;object-fit:contain;filter:drop-shadow(0 8px 16px rgba(74,48,123,.18))}.login-reference-brand strong{display:block;font-size:18px;letter-spacing:1.1px;color:#26215A;font-weight:950}.login-reference-brand span{display:block;font-size:10px;letter-spacing:1.1px;color:#5F5A87;margin-top:2px}.login-about{padding:9px 15px;border-radius:999px;background:rgba(255,255,255,.32);border:1px solid rgba(255,255,255,.5);color:#282254;font-size:11px;font-weight:800;backdrop-filter:blur(12px)}
.login-reference > [data-testid="stHorizontalBlock"]{position:relative;z-index:5;max-width:1240px;margin:0 auto!important;align-items:center!important}.login-reference-art{height:700px;position:relative;overflow:hidden}.ribbon{position:absolute;height:105px;width:850px;border-radius:999px;transform:rotate(-30deg);background:linear-gradient(90deg,rgba(216,252,255,.85),rgba(255,236,250,.90),rgba(255,255,255,.50));box-shadow:0 18px 38px rgba(88,74,145,.12),inset 0 2px 5px rgba(255,255,255,.7)}.ribbon-one{left:-210px;top:180px;transform:rotate(-29deg)}.ribbon-two{left:110px;top:-70px;width:780px;transform:rotate(-66deg)}.ribbon-three{left:-260px;top:500px;width:900px;transform:rotate(27deg);opacity:.72}
.orb{position:absolute;border-radius:50%;background:radial-gradient(circle at 31% 25%,rgba(255,255,255,.96) 0 8%,rgba(232,253,255,.90) 14%,rgba(169,207,255,.88) 48%,rgba(119,92,240,.94) 79%,rgba(221,118,232,.88) 100%);box-shadow:inset -18px -24px 35px rgba(92,44,212,.18),inset 14px 13px 22px rgba(255,255,255,.58),0 22px 40px rgba(86,68,166,.20);z-index:3}.orb-large{width:250px;height:250px;left:150px;top:245px}.orb-medium{width:130px;height:130px;left:78px;top:122px}.orb-small-one{width:68px;height:68px;left:385px;top:254px}.orb-small-two{width:74px;height:74px;left:115px;top:505px}.orb-tiny{width:42px;height:42px;left:400px;top:555px}.platform{position:absolute;width:430px;height:92px;left:58px;bottom:74px;border-radius:50%;background:linear-gradient(90deg,#69F0F0,#C5F1F6 40%,#F0B9F0 75%,#A56CEB);box-shadow:0 18px 28px rgba(93,74,165,.24),inset 0 4px 8px rgba(255,255,255,.68);z-index:2;transform:perspective(300px) rotateX(54deg)}.platform:after{content:"";position:absolute;left:6%;right:6%;bottom:-14px;height:28px;border-radius:50%;background:linear-gradient(90deg,#55C7D2,#9E6AE5);filter:blur(1px);z-index:-1}.art-caption{position:absolute;left:62px;bottom:28px;font-size:9px;letter-spacing:2.1px;color:#514B82;font-weight:900;z-index:4}
.login-reference-card{width:100%;min-height:610px;padding:42px 42px 34px;border-radius:30px;background:rgba(242,246,255,.42);border:1px solid rgba(255,255,255,.60);box-shadow:0 24px 70px rgba(75,63,137,.18),inset 0 1px 0 rgba(255,255,255,.65);backdrop-filter:blur(22px);-webkit-backdrop-filter:blur(22px);display:flex;flex-direction:column;justify-content:center}.login-card-logo{text-align:center;margin-bottom:16px}.login-card-logo img{width:64px;height:64px;object-fit:contain;filter:drop-shadow(0 9px 16px rgba(79,53,154,.18))}.login-card-title{text-align:center;color:#27205B;font-size:28px;font-weight:900;letter-spacing:-.7px}.login-card-subtitle{text-align:center;color:#665F93;font-size:12px;margin:7px 0 24px}
.login-reference-card [data-testid="stTextInput"]{margin-bottom:12px!important}.login-reference-card [data-testid="stTextInput"] input{height:50px!important;min-height:50px!important;border-radius:13px!important;background:rgba(255,255,255,.88)!important;border:1px solid rgba(115,95,160,.10)!important;box-shadow:0 6px 16px rgba(82,70,139,.06)!important;color:#332B62!important;font-size:12px!important;padding:0 15px!important}.login-reference-card [data-testid="stTextInput"] input::placeholder{color:#A09CB6!important}.login-forgot{text-align:right;color:#5E4AC8;font-size:10px;font-weight:750;margin:-3px 2px 15px}.login-reference-card .stFormSubmitButton button{height:50px!important;min-height:50px!important;border-radius:14px!important;background:linear-gradient(90deg,#5367F5,#8654F4,#D65CE5)!important;color:#fff!important;border:0!important;box-shadow:0 13px 26px rgba(89,79,212,.24)!important;font-size:13px!important;font-weight:850!important}.login-reference-card .stFormSubmitButton button *{color:#fff!important}.login-or{display:flex;align-items:center;gap:10px;margin:17px 0 12px;color:#716B8E;font-size:10px}.login-or span{height:1px;background:rgba(104,89,148,.18);flex:1}.login-or b{font-weight:700}.login-reference-card .stButton>button{height:50px!important;min-height:50px!important;border-radius:14px!important;background:rgba(255,255,255,.22)!important;border:1px solid rgba(117,91,227,.55)!important;color:#392A79!important;font-size:12px!important;font-weight:850!important;box-shadow:none!important}.login-reference-card .stButton>button:hover{background:rgba(255,255,255,.36)!important;transform:none!important}.login-reference-card .stButton>button *{color:#392A79!important}.login-signup{text-align:center;color:#6F688A;font-size:10px;margin-top:20px}.login-signup b{color:#6549C7}.login-demo{text-align:center;color:#7A7392;font-size:9px;margin-top:12px}.login-demo b{color:#5B4A9B}.login-security{position:relative;z-index:8;text-align:center;color:#30275E;font-size:12px;font-weight:800;margin:5px 0 0}.login-security span{font-size:9px;color:#6B6590;font-weight:500}
@media(max-width:1050px){:root{--rail:210px}.login-reference-art{height:620px}.login-reference-card{min-height:570px;padding:34px}.orb-large{left:110px;top:220px}.platform{left:20px}.ribbon-one{left:-280px}.login-card-title{font-size:25px}}@media(max-width:850px){:root{--rail:195px}[data-testid="stSidebar"]{width:var(--rail)!important;min-width:var(--rail)!important;max-width:var(--rail)!important}[data-testid="stAppViewContainer"] .main{margin-left:var(--rail)!important;width:calc(100% - var(--rail))!important}.login-reference-art{height:480px}.login-reference-card{min-height:540px}.orb-large{width:190px;height:190px;left:80px;top:180px}.orb-medium{width:95px;height:95px;left:35px;top:90px}.orb-small-one{width:52px;height:52px;left:300px;top:190px}.orb-small-two{width:56px;height:56px;left:65px;top:350px}.platform{width:340px;height:70px;left:15px;bottom:42px}.art-caption{left:25px;bottom:16px}}@media(max-width:650px){[data-testid="stMainBlockContainer"]{padding:0 16px 32px!important}.login-reference-brand img{width:42px;height:42px}.login-reference-brand strong{font-size:14px}.login-reference-brand span{font-size:8px}.login-reference-art{height:390px}.login-reference-card{min-height:520px;padding:28px 22px}.login-card-logo img{width:54px;height:54px}.login-card-title{font-size:23px}.ribbon-one{left:-260px;top:130px}.ribbon-two{left:30px;top:-80px}.ribbon-three{left:-260px;top:340px}.orb-large{width:145px;height:145px;left:70px;top:150px}.orb-medium{width:72px;height:72px;left:28px;top:75px}.orb-small-one{width:40px;height:40px;left:235px;top:155px}.orb-small-two{width:42px;height:42px;left:45px;top:285px}.orb-tiny{width:28px;height:28px;left:245px;top:300px}.platform{width:270px;height:55px;left:10px;bottom:36px}.art-caption{font-size:7px;left:18px}}
</style>
"""
st.markdown(FINAL_CSS, unsafe_allow_html=True)

# ---------- Final alignment + pastel navigation overrides ----------
ALIGN_CSS = r"""
<style>
html,body,[data-testid="stAppViewContainer"],[data-testid="stMainBlockContainer"],section.main{background:#F7F4FA!important;color:#403751!important}
[data-testid="stSidebar"]{display:block!important;visibility:visible!important;position:fixed!important;left:0!important;top:0!important;bottom:0!important;width:236px!important;min-width:236px!important;max-width:236px!important;height:100vh!important;z-index:10000!important;overflow-y:auto!important;overflow-x:hidden!important;background:linear-gradient(180deg,#F4E4EC 0%,#EEE8FA 50%,#E2F0F7 100%)!important;border-right:1px solid rgba(126,111,171,.15)!important;box-shadow:8px 0 28px rgba(111,91,145,.10)!important}
[data-testid="stSidebar"]>div:first-child{height:100%!important;padding:18px 12px 24px!important}
[data-testid="stSidebarCollapseButton"]{display:none!important}[data-testid="stSidebarNav"]{display:none!important}
.sidebar-brand{display:flex;align-items:center;gap:10px;padding:10px 9px 18px;border-bottom:1px solid rgba(126,111,171,.13);margin-bottom:10px}.sidebar-brand img{width:38px;height:38px;border-radius:12px;object-fit:contain}.sidebar-brand b{display:block;font-size:12px;letter-spacing:1.2px;color:#403651}.sidebar-brand span{display:block;font-size:8px;letter-spacing:1px;color:#81758E;margin-top:3px}
.side-label{font-size:8px!important;letter-spacing:1.8px!important;text-transform:uppercase!important;color:#8E647B!important;font-weight:950!important;margin:17px 7px 7px!important}
[data-testid="stSidebar"] .stButton{margin:0!important}[data-testid="stSidebar"] .stButton>button{width:100%!important;min-height:42px!important;height:42px!important;justify-content:flex-start!important;text-align:left!important;padding:7px 11px!important;margin:3px 0!important;border-radius:12px!important;border:1px solid transparent!important;background:rgba(255,255,255,.34)!important;color:#514865!important;box-shadow:none!important;font-size:11px!important;font-weight:800!important}[data-testid="stSidebar"] .stButton>button:hover{background:linear-gradient(90deg,#F7D9E5,#E6DFF7,#DDEEF7)!important;border-color:rgba(255,255,255,.85)!important;transform:translateX(2px)!important}[data-testid="stSidebar"] .stButton>button[kind="primary"]{background:linear-gradient(90deg,#EEC7D8,#DCD3F4,#CFE8F3)!important;color:#433852!important;border-color:rgba(255,255,255,.9)!important;box-shadow:inset 3px 0 #C77E9F,0 6px 16px rgba(110,91,145,.10)!important}[data-testid="stSidebar"] .stButton>button p,[data-testid="stSidebar"] .stButton>button span{color:#514865!important}
.side-note{margin:20px 7px 0!important;padding:12px 8px!important;border-top:1px solid rgba(126,111,171,.13)!important;font-size:9px!important;line-height:1.5!important;color:#81768B!important}
[data-testid="stAppViewContainer"] .main{margin-left:236px!important;width:calc(100% - 236px)!important;min-width:0!important}[data-testid="stMainBlockContainer"]{width:100%!important;max-width:none!important;margin:0!important;padding:0 34px 58px!important}
.stHorizontalBlock:has(.dfa-topbar-brand){position:sticky!important;top:0!important;z-index:9000!important;width:calc(100% + 68px)!important;margin:0 -34px 28px!important;padding:0 28px!important;min-height:72px!important;background:rgba(255,253,250,.93)!important;backdrop-filter:blur(18px)!important;-webkit-backdrop-filter:blur(18px)!important;border-bottom:1px solid rgba(126,111,171,.14)!important;box-shadow:0 6px 22px rgba(111,91,145,.07)!important;border-radius:0!important}
.dfa-topbar-brand{display:flex!important;align-items:center!important;gap:10px!important;height:72px!important}.dfa-topbar-brand img{width:38px!important;height:38px!important;border-radius:12px!important}.dfa-topbar-brand strong{font-size:14px!important;color:#403651!important}.dfa-topbar-brand span{font-size:8px!important;color:#8A7D93!important;letter-spacing:1.1px!important}
.stPopover>button{min-height:40px!important;border-radius:12px!important;background:linear-gradient(90deg,#FFF7F2,#F0EBFA)!important;border:1px solid rgba(126,111,171,.16)!important;color:#514666!important;box-shadow:0 5px 14px rgba(111,91,145,.07)!important;font-size:11px!important;font-weight:850!important}.stPopover>button *{color:#514666!important}[data-testid="stPopoverBody"]{background:#FFF9F5!important;border:1px solid rgba(126,111,171,.14)!important;border-radius:14px!important;box-shadow:0 16px 34px rgba(111,91,145,.14)!important}[data-testid="stPopoverBody"] button{background:linear-gradient(90deg,#FFF7F2,#F3ECFA)!important;color:#514666!important;border:1px solid rgba(126,111,171,.10)!important;border-radius:10px!important}[data-testid="stPopoverBody"] button:hover{background:linear-gradient(90deg,#F7D9E5,#E7E0F7,#DDEEF7)!important}.library-pop-title{font-size:8px!important;letter-spacing:1.6px!important;color:#927188!important;font-weight:900!important;margin-bottom:8px!important}.user-pop-head{display:flex;align-items:center;gap:9px;padding:3px 2px 12px}.user-avatar{width:32px;height:32px;border-radius:50%;display:flex;align-items:center;justify-content:center;background:linear-gradient(135deg,#D995B2,#9B8AD5);color:#FFF9F4;font-weight:900}.user-pop-head b{color:#514666}.user-pop-head span{display:block;font-size:9px;color:#8A7F91;margin-top:2px}
.dfa-title{margin-top:6px!important}.dfa-desc{margin-bottom:24px!important}.dfa-hero{width:100%!important}.stButton>button,.stFormSubmitButton>button{font-size:11px!important}
/* login reference, with the actual Streamlit columns acting as the two aligned cards */
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{background:linear-gradient(135deg,#AFCDF2 0%,#C8C6F1 45%,#DDA7E5 100%)!important;overflow-x:hidden!important}body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{max-width:none!important;padding:0 38px 24px!important;margin:0!important}body:has(.auth-page-marker) .main{margin-left:0!important;width:100%!important}body:has(.auth-page-marker) .login-reference{min-height:100vh!important;padding:10px 0 18px!important;overflow:hidden!important}.login-reference-header{margin:0 34px 8px!important;height:58px!important;align-items:center!important}.login-reference-brand img{width:50px!important;height:50px!important}.login-reference-brand strong{font-size:18px!important;letter-spacing:1.4px!important;color:#272052!important}.login-reference-brand span{font-size:9px!important;color:#615A85!important}.login-about{padding:9px 15px!important;background:rgba(255,255,255,.26)!important;color:#2D2755!important}
body:has(.auth-page-marker) [data-testid="stHorizontalBlock"]{max-width:1320px!important;margin:0 auto!important;align-items:stretch!important;gap:24px!important}body:has(.auth-page-marker) [data-testid="stHorizontalBlock"] > div:first-child{flex:1.08 1 0!important;min-width:0!important;min-height:680px!important;padding:0!important;border-radius:34px!important;overflow:hidden!important}body:has(.auth-page-marker) [data-testid="stHorizontalBlock"] > div:nth-child(2){flex:.92 1 0!important;min-width:390px!important;min-height:680px!important;padding:48px 52px!important;border-radius:34px!important;background:rgba(245,243,255,.38)!important;border:1px solid rgba(255,255,255,.62)!important;box-shadow:0 24px 65px rgba(75,63,137,.18),inset 0 1px 0 rgba(255,255,255,.65)!important;backdrop-filter:blur(22px)!important;-webkit-backdrop-filter:blur(22px)!important;display:flex!important;flex-direction:column!important;justify-content:center!important}
.login-reference-art{height:680px!important;width:100%!important;border-radius:34px!important;background:transparent!important}.ribbon-one{left:-220px!important;top:190px!important}.ribbon-two{left:120px!important;top:-80px!important}.ribbon-three{left:-260px!important;top:500px!important}.orb-large{left:145px!important;top:235px!important}.orb-medium{left:70px!important;top:110px!important}.orb-small-one{left:385px!important;top:250px!important}.orb-small-two{left:95px!important;top:500px!important}.orb-tiny{left:405px!important;top:545px!important}.platform{left:50px!important;bottom:72px!important}.art-caption{left:54px!important;bottom:27px!important}.login-card-logo{text-align:center!important;margin-bottom:14px!important}.login-card-logo img{width:64px!important;height:64px!important}.login-card-title{text-align:center!important;font-size:30px!important;line-height:1.12!important;color:#2E285D!important}.login-card-subtitle{text-align:center!important;font-size:12px!important;color:#6B6590!important;margin:8px 0 25px!important}
body:has(.auth-page-marker) [data-testid="stTextInput"]{margin-bottom:12px!important}body:has(.auth-page-marker) [data-testid="stTextInput"] input{height:52px!important;min-height:52px!important;width:100%!important;border-radius:14px!important;background:rgba(255,255,255,.90)!important;border:1px solid rgba(95,78,150,.16)!important;color:#3B3365!important;box-shadow:0 6px 16px rgba(82,70,139,.06)!important;padding:0 16px!important}body:has(.auth-page-marker) [data-testid="stTextInput"] input::placeholder{color:#A09CB6!important}.login-forgot{text-align:right!important;color:#604FC2!important;font-size:10px!important;font-weight:800!important;margin:-2px 2px 14px!important}.login-reference-card{display:contents!important}body:has(.auth-page-marker) .stFormSubmitButton button{width:100%!important;border:0!important;border-radius:14px!important;background:linear-gradient(90deg,#5367F5,#8654F4,#D65CE5)!important;color:#FFF!important;box-shadow:0 13px 26px rgba(89,79,212,.24)!important;font-weight:850!important}body:has(.auth-page-marker) .stFormSubmitButton button *{color:#FFF!important}.login-or{display:flex!important;align-items:center!important;gap:10px!important;margin:18px 0 13px!important}.login-or span{height:1px!important;background:rgba(104,89,148,.20)!important;flex:1!important}.login-or b{color:#716B8E!important;font-size:10px!important}body:has(.auth-page-marker) #guest_login button,body:has(.auth-page-marker) .stButton>button{height:50px!important;min-height:50px!important;border-radius:14px!important;background:rgba(255,255,255,.30)!important;border:1px solid rgba(117,91,227,.48)!important;color:#392A79!important;box-shadow:none!important;font-weight:850!important}body:has(.auth-page-marker) #guest_login button *{color:#392A79!important}.login-signup{text-align:center!important;color:#6F688A!important;font-size:10px!important;margin-top:20px!important}.login-signup b{color:#6549C7!important}.login-demo{text-align:center!important;color:#7A7392!important;font-size:9px!important;margin-top:12px!important}.login-demo b{color:#5B4A9B!important}.login-security{text-align:center!important;color:#30275E!important;font-size:12px!important;font-weight:800!important;margin:12px 0 0!important}.login-security span{font-size:9px!important;color:#6B6590!important;font-weight:500!important}
@media(max-width:1000px){body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{padding:0 20px 20px!important}.login-reference-header{margin:0 18px 8px!important}.login-reference{overflow:auto!important}.login-reference-art{height:580px!important}body:has(.auth-page-marker) [data-testid="stHorizontalBlock"]{gap:18px!important}body:has(.auth-page-marker) [data-testid="stHorizontalBlock"] > div:nth-child(2){min-width:350px!important;padding:38px 34px!important}}
@media(max-width:760px){body:has(.auth-page-marker) [data-testid="stHorizontalBlock"]{display:block!important}.login-reference-art{height:430px!important}.login-reference-header{height:auto!important}.login-about{display:none!important}body:has(.auth-page-marker) [data-testid="stHorizontalBlock"] > div:first-child,body:has(.auth-page-marker) [data-testid="stHorizontalBlock"] > div:nth-child(2){min-width:0!important;min-height:auto!important;margin-bottom:16px!important;border-radius:26px!important}body:has(.auth-page-marker) [data-testid="stHorizontalBlock"] > div:nth-child(2){padding:30px 24px!important}}
</style>
"""
st.markdown(ALIGN_CSS, unsafe_allow_html=True)

# ---------- Final layout correction ----------
FINAL_LAYOUT_FIX = r"""
<style>
/* ===== APP SHELL: fixed pastel sidebar + non-overlapping content ===== */
:root{--dream-rail:236px;--dream-nav:72px}
html,body{background:#F7F4FA!important;color:#403751!important}
[data-testid="stSidebar"]{
  display:block!important;visibility:visible!important;
  position:fixed!important;left:0!important;top:0!important;bottom:0!important;
  width:var(--dream-rail)!important;min-width:var(--dream-rail)!important;max-width:var(--dream-rail)!important;
  height:100vh!important;z-index:100000!important;overflow-y:auto!important;overflow-x:hidden!important;
  background:linear-gradient(180deg,#F4E4EC 0%,#EEE8FA 50%,#E2F0F7 100%)!important;
  border-right:1px solid rgba(126,111,171,.15)!important;
  box-shadow:8px 0 28px rgba(111,91,145,.10)!important;
}
[data-testid="stSidebar"]>div:first-child{height:100%!important;padding:18px 12px 24px!important}
[data-testid="stSidebarCollapseButton"],button[aria-label="Collapse sidebar"],button[aria-label="Expand sidebar"],button[data-testid="stSidebarCollapseButton"]{display:none!important}
/* Streamlit has used several main-container selectors across versions; cover them all. */
section.main,
[data-testid="stAppViewContainer"] .main,
[data-testid="stMain"]{
  margin-left:var(--dream-rail)!important;
  width:calc(100% - var(--dream-rail))!important;
  min-width:0!important;
  box-sizing:border-box!important;
}
[data-testid="stMainBlockContainer"]{
  width:100%!important;max-width:none!important;margin:0!important;
  padding:0 34px 58px!important;box-sizing:border-box!important;
}
/* Navbar lives completely inside the content rail. */
.stHorizontalBlock:has(.dfa-topbar-brand){
  position:sticky!important;top:0!important;z-index:90000!important;
  width:calc(100% + 68px)!important;margin:0 -34px 28px!important;
  min-height:var(--dream-nav)!important;padding:0 28px!important;
  box-sizing:border-box!important;
  background:rgba(255,253,250,.96)!important;
  border-bottom:1px solid rgba(126,111,171,.14)!important;
  box-shadow:0 6px 22px rgba(111,91,145,.07)!important;
  backdrop-filter:blur(18px)!important;-webkit-backdrop-filter:blur(18px)!important;
}
.stHorizontalBlock:has(.dfa-topbar-brand)>div{min-width:0!important}
.dfa-topbar-brand{height:72px!important;display:flex!important;align-items:center!important;gap:10px!important;padding:0!important;white-space:nowrap!important}
.dfa-topbar-brand img{width:38px!important;height:38px!important;border-radius:12px!important}
.dfa-topbar-brand strong{font-size:14px!important;color:#403651!important}
.dfa-topbar-brand span{font-size:8px!important;color:#8A7D93!important;letter-spacing:1.1px!important}
/* Separate library destinations — no library popover and no Studio items in the navbar. */
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button,
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button{
  min-height:38px!important;height:38px!important;width:100%!important;
  border-radius:11px!important;padding:4px 7px!important;
  font-size:9px!important;font-weight:850!important;white-space:nowrap!important;
  background:linear-gradient(135deg,#F8EAF0,#EEE9F9,#E9F5F8)!important;
  color:#5A4E70!important;border:1px solid rgba(126,111,171,.13)!important;
  box-shadow:0 4px 12px rgba(111,91,145,.06)!important;transform:none!important;
}
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button:hover,
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button:hover{
  background:linear-gradient(135deg,#F3D8E4,#E2D8F5,#DCEEF5)!important;
  transform:translateY(-1px)!important;
}
/* Settings popover is pastel, never black. */
[data-testid="stPopoverBody"]{background:#FFF9F5!important;color:#514666!important;border:1px solid rgba(126,111,171,.14)!important;box-shadow:0 16px 34px rgba(111,91,145,.14)!important}
[data-testid="stPopoverBody"] *{color:#514666!important}
[data-testid="stPopoverBody"] button{background:linear-gradient(90deg,#FFF7F2,#F3ECFA)!important;color:#514666!important;border:1px solid rgba(126,111,171,.10)!important}
/* Force the application into light pastel surfaces even if a stale dark marker exists. */
html:has(.dfa-theme-dark) [data-testid="stAppViewContainer"],
html:has(.dfa-theme-dark) section.main,
html:has(.dfa-theme-dark) [data-testid="stMainBlockContainer"]{background:#F7F4FA!important;color:#403751!important}
html:has(.dfa-theme-dark) [data-testid="stSidebar"]{background:linear-gradient(180deg,#F4E4EC 0%,#EEE8FA 50%,#E2F0F7 100%)!important;color:#514865!important}
html:has(.dfa-theme-dark) [data-testid="stSidebar"] *{color:#514865!important}

/* ===== LOGIN: keep the whole design above the fold ===== */
body:has(.auth-page-marker) [data-testid="stSidebar"],
body:has(.auth-page-marker) .stHorizontalBlock:has(.dfa-topbar-brand){display:none!important}
body:has(.auth-page-marker) section.main,
body:has(.auth-page-marker) [data-testid="stAppViewContainer"] .main,
body:has(.auth-page-marker) [data-testid="stMain"]{margin-left:0!important;width:100%!important}
body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{
  max-width:none!important;width:100%!important;margin:0!important;
  padding:0 26px 16px!important;box-sizing:border-box!important;
}
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{
  min-height:100vh!important;height:100vh!important;overflow:hidden!important;
  background:linear-gradient(135deg,#AFCDF2 0%,#C8C6F1 45%,#DDA7E5 100%)!important;
}
body:has(.auth-page-marker) .login-reference{
  min-height:100vh!important;height:100vh!important;padding:8px 0 10px!important;
  overflow:hidden!important;box-sizing:border-box!important;
}
body:has(.auth-page-marker) .login-reference-header{
  max-width:1320px!important;margin:0 auto 6px!important;height:58px!important;
  display:flex!important;align-items:center!important;justify-content:space-between!important;
}
body:has(.auth-page-marker) .login-reference-brand{display:flex!important;align-items:center!important;gap:10px!important}
body:has(.auth-page-marker) .login-reference-brand img{width:48px!important;height:48px!important}
body:has(.auth-page-marker) .login-reference-brand strong{font-size:17px!important;color:#272052!important;letter-spacing:1.4px!important}
body:has(.auth-page-marker) .login-reference-brand span{font-size:8px!important;color:#615A85!important;letter-spacing:1.5px!important}
body:has(.auth-page-marker) .login-about{padding:8px 14px!important;border-radius:999px!important;background:rgba(255,255,255,.27)!important;color:#2D2755!important;border:1px solid rgba(255,255,255,.48)!important}
body:has(.auth-page-marker) .login-reference>.stHorizontalBlock{
  max-width:1320px!important;height:calc(100vh - 88px)!important;min-height:0!important;
  margin:0 auto!important;display:flex!important;align-items:stretch!important;gap:22px!important;
}
body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:first-child{
  flex:1.08 1 0!important;min-width:0!important;height:100%!important;min-height:0!important;
  padding:0!important;border-radius:30px!important;overflow:hidden!important;
}
body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2){
  flex:.92 1 0!important;min-width:380px!important;height:100%!important;min-height:0!important;
  padding:30px 44px!important;border-radius:30px!important;
  background:rgba(245,243,255,.43)!important;border:1px solid rgba(255,255,255,.65)!important;
  box-shadow:0 24px 65px rgba(75,63,137,.16),inset 0 1px 0 rgba(255,255,255,.65)!important;
  backdrop-filter:blur(22px)!important;-webkit-backdrop-filter:blur(22px)!important;
  display:block!important;box-sizing:border-box!important;overflow:hidden!important;
}
/* Artwork fills the left half instead of pushing the form downward. */
body:has(.auth-page-marker) .login-reference-art{height:100%!important;min-height:0!important;width:100%!important;border-radius:30px!important}
body:has(.auth-page-marker) .ribbon-one{left:-220px!important;top:150px!important}
body:has(.auth-page-marker) .ribbon-two{left:110px!important;top:-80px!important}
body:has(.auth-page-marker) .ribbon-three{left:-260px!important;top:470px!important}
body:has(.auth-page-marker) .orb-large{left:140px!important;top:205px!important}
body:has(.auth-page-marker) .orb-medium{left:65px!important;top:92px!important}
body:has(.auth-page-marker) .orb-small-one{left:375px!important;top:225px!important}
body:has(.auth-page-marker) .orb-small-two{left:90px!important;top:450px!important}
body:has(.auth-page-marker) .orb-tiny{left:395px!important;top:495px!important}
body:has(.auth-page-marker) .platform{left:46px!important;bottom:58px!important}
body:has(.auth-page-marker) .art-caption{left:50px!important;bottom:22px!important}
/* Form is top-aligned and compact: no giant empty area above the fields. */
body:has(.auth-page-marker) .login-card-logo{text-align:center!important;margin:0 0 9px!important}
body:has(.auth-page-marker) .login-card-logo img{width:56px!important;height:56px!important}
body:has(.auth-page-marker) .login-card-title{text-align:center!important;font-size:29px!important;line-height:1.1!important;color:#2E285D!important;margin:0!important}
body:has(.auth-page-marker) .login-card-subtitle{text-align:center!important;font-size:11px!important;color:#6B6590!important;margin:7px 0 18px!important}
body:has(.auth-page-marker) [data-testid="stTextInput"]{margin-bottom:10px!important}
body:has(.auth-page-marker) [data-testid="stTextInput"] input{height:48px!important;min-height:48px!important;border-radius:13px!important;background:rgba(255,255,255,.94)!important;border:1px solid rgba(95,78,150,.16)!important;color:#3B3365!important}
body:has(.auth-page-marker) .login-forgot{margin:-1px 2px 10px!important}
body:has(.auth-page-marker) .stFormSubmitButton button{height:48px!important;min-height:48px!important;border-radius:13px!important}
body:has(.auth-page-marker) .login-or{margin:12px 0 10px!important}
body:has(.auth-page-marker) #guest_login button,body:has(.auth-page-marker) .stButton>button{height:46px!important;min-height:46px!important;border-radius:13px!important}
body:has(.auth-page-marker) .login-signup{margin-top:13px!important}
body:has(.auth-page-marker) .login-demo{margin-top:9px!important}
body:has(.auth-page-marker) .login-security{margin-top:7px!important;font-size:11px!important}
body:has(.auth-page-marker) .login-security{position:fixed!important;left:0!important;right:0!important;bottom:8px!important;margin:0!important;z-index:20!important;pointer-events:none!important}

@media(max-width:1000px){
 :root{--dream-rail:210px}
 [data-testid="stSidebar"]{width:var(--dream-rail)!important;min-width:var(--dream-rail)!important;max-width:var(--dream-rail)!important}
 section.main,[data-testid="stAppViewContainer"] .main,[data-testid="stMain"]{margin-left:var(--dream-rail)!important;width:calc(100% - var(--dream-rail))!important}
 body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2){min-width:350px!important;padding:26px 30px!important}
 body:has(.auth-page-marker) .login-card-title{font-size:26px!important}
}
@media(max-width:760px){
 body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{padding:0 14px 14px!important}
 body:has(.auth-page-marker) .login-reference{height:auto!important;min-height:100vh!important;overflow:auto!important}
 body:has(.auth-page-marker) .login-reference-header{height:54px!important}
 body:has(.auth-page-marker) .login-about{display:none!important}
 body:has(.auth-page-marker) .login-reference>.stHorizontalBlock{height:auto!important;display:block!important}
 body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:first-child{height:300px!important;margin-bottom:14px!important}
 body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2){height:auto!important;min-width:0!important;padding:26px 22px!important;margin-bottom:14px!important}
}

/* ===== FINAL USER TWEAKS: slightly darker pastel shell + clean spacing ===== */
:root{
  --bg:#EEEAF3!important;
  --surface:#F7F2F4!important;
  --surface-2:#EEE8F1!important;
  --text:#3B3452!important;
  --muted:#746D82!important;
}
html,body,[data-testid="stAppViewContainer"],section.main,[data-testid="stMainBlockContainer"]{
  background:#EEEAF3!important;
  color:#3B3452!important;
}
/* Slightly richer, darker pastel sidebar — still no black. */
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#E8D3DF 0%,#E2DDF0 52%,#D8E8F0 100%)!important;
}
/* Sidebar sits a little higher, with comfortable breathing room from the navbar. */
[data-testid="stSidebar"]>div:first-child{padding-top:10px!important}
.sidebar-brand{margin-top:4px!important}
.side-label{margin-top:14px!important}
/* Keep the navbar visually separated from the sidebar rail. */
.stHorizontalBlock:has(.dfa-topbar-brand){
  margin-top:8px!important;
  margin-bottom:24px!important;
  background:linear-gradient(90deg,rgba(232,219,231,.97),rgba(225,221,240,.97),rgba(216,233,240,.97))!important;
  border-bottom-color:rgba(110,92,137,.20)!important;
  box-shadow:0 7px 24px rgba(92,74,118,.10)!important;
}
/* Slightly darker nav buttons for better contrast. */
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button,
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button{
  background:linear-gradient(135deg,#F0E1E8,#E6E1F1,#DFEEF2)!important;
  color:#4D4562!important;
  border-color:rgba(105,88,130,.18)!important;
}
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button:hover,
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button:hover{
  background:linear-gradient(135deg,#E7C9D9,#DCD5EE,#D2E5EC)!important;
  border-color:rgba(105,88,130,.28)!important;
}
/* Slightly deeper cards/content, but keep the pastel aesthetic. */
.dfa-card,[data-testid="stMetric"]{background:#F7F2F4!important}
.dfa-hero{background:radial-gradient(circle at 85% 18%,rgba(189,216,234,.70),transparent 25%),radial-gradient(circle at 12% 90%,rgba(231,190,207,.72),transparent 32%),linear-gradient(135deg,#F5E8E0,#E9E4F3 55%,#E0EFF4)!important}
/* If a stale login marker ever exists, hide the login UI completely. */
body:has(.auth-page-marker) .login-reference,
body:has(.auth-page-marker) .login-clean{display:none!important}

</style>
"""
st.markdown(FINAL_LAYOUT_FIX, unsafe_allow_html=True)

st.markdown(r"""
<style>
/* ===== LAST POLISH: stable alignment, pastel nav, visible login artwork ===== */
:root{--dream-rail:236px;--dream-nav:68px}

/* App canvas */
html,body,[data-testid="stAppViewContainer"],[data-testid="stMainBlockContainer"],section.main,
[data-testid="stAppViewContainer"] .main,[data-testid="stMain"]{
  background:#F7F4FA!important;color:#403751!important;
}

/* Permanent sidebar: slightly higher/compact options */
[data-testid="stSidebar"]{
  position:fixed!important;left:0!important;top:0!important;bottom:0!important;
  width:var(--dream-rail)!important;min-width:var(--dream-rail)!important;max-width:var(--dream-rail)!important;
  height:100vh!important;z-index:100000!important;overflow-y:auto!important;overflow-x:hidden!important;
  background:linear-gradient(180deg,#F4E4EC 0%,#EEE8FA 50%,#E2F0F7 100%)!important;
  border-right:1px solid rgba(126,111,171,.15)!important;
  box-shadow:8px 0 28px rgba(111,91,145,.10)!important;
}
[data-testid="stSidebar"]>div:first-child{padding:8px 12px 20px!important;height:100%!important}
[data-testid="stSidebarCollapseButton"],button[aria-label="Collapse sidebar"],button[aria-label="Expand sidebar"]{display:none!important}
.sidebar-brand{margin-top:0!important;padding:6px 9px 13px!important;margin-bottom:7px!important}
.side-label{margin:8px 9px 4px!important}
[data-testid="stSidebar"] .stButton>button{
  min-height:35px!important;height:35px!important;margin:2px 0!important;padding:5px 10px!important;
  border-radius:11px!important;background:rgba(255,255,255,.28)!important;
  border:1px solid transparent!important;color:#4A4263!important;box-shadow:none!important;
}
[data-testid="stSidebar"] .stButton>button:hover{
  background:linear-gradient(90deg,#F3D8E4,#E3DCF7,#DDEFF6)!important;
  border-color:rgba(126,111,171,.22)!important;
  box-shadow:0 0 0 3px rgba(217,138,167,.10),0 7px 18px rgba(111,91,145,.10)!important;
  transform:translateX(2px)!important;
}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{
  background:linear-gradient(90deg,#F0CBDC,#DED6F5,#D5EAF4)!important;
  border-color:rgba(255,255,255,.78)!important;
  box-shadow:inset 3px 0 #D98AA7,0 7px 18px rgba(111,91,145,.11)!important;
}
.side-note{margin-top:7px!important;padding-top:8px!important}

/* Main content reserves the sidebar width, so nothing can overlap it */
section.main,[data-testid="stAppViewContainer"] .main,[data-testid="stMain"]{
  margin-left:var(--dream-rail)!important;width:calc(100% - var(--dream-rail))!important;
  min-width:0!important;box-sizing:border-box!important;
}
[data-testid="stMainBlockContainer"]{
  width:100%!important;max-width:none!important;margin:0!important;
  padding:0 34px 58px!important;box-sizing:border-box!important;
}

/* Sticky navbar: same family as sidebar, never black */
.stHorizontalBlock:has(.dfa-topbar-brand){
  position:sticky!important;top:0!important;z-index:90000!important;
  width:calc(100% + 68px)!important;margin:0 -34px 24px!important;
  min-height:var(--dream-nav)!important;padding:0 26px!important;box-sizing:border-box!important;
  background:linear-gradient(90deg,#F4E4EC 0%,#EEE8FA 50%,#E2F0F7 100%)!important;
  border-bottom:1px solid rgba(126,111,171,.16)!important;
  box-shadow:0 7px 22px rgba(111,91,145,.09)!important;
  backdrop-filter:blur(18px)!important;-webkit-backdrop-filter:blur(18px)!important;
}
.stHorizontalBlock:has(.dfa-topbar-brand)>div{min-width:0!important}
.dfa-topbar-brand{height:68px!important;display:flex!important;align-items:center!important;gap:10px!important;padding:0!important;white-space:nowrap!important}
.dfa-topbar-brand img{width:38px!important;height:38px!important;border-radius:12px!important}
.dfa-topbar-brand strong{font-size:14px!important;color:#403651!important}
.dfa-topbar-brand span{font-size:8px!important;color:#8A7D93!important;letter-spacing:1.1px!important}

/* Each Library destination is a separate button */
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button,
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button{
  min-height:38px!important;height:38px!important;width:100%!important;
  border-radius:12px!important;padding:4px 9px!important;
  font-size:10px!important;font-weight:850!important;white-space:nowrap!important;
  background:rgba(255,255,255,.34)!important;color:#514665!important;
  border:1px solid rgba(126,111,171,.14)!important;
  box-shadow:0 4px 12px rgba(111,91,145,.05)!important;
  transition:all .16s ease!important;
}
/* Visible box OUTSIDE the option on hover */
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button:hover,
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button:hover{
  background:linear-gradient(135deg,#F3D8E4,#E2D8F5,#DCEEF5)!important;
  border-color:rgba(126,111,171,.34)!important;
  box-shadow:0 0 0 3px rgba(217,138,167,.16),0 10px 22px rgba(111,91,145,.12)!important;
  transform:translateY(-1px)!important;
}
[data-testid="stPopoverBody"]{background:#FFF9F5!important;color:#514666!important;border:1px solid rgba(126,111,171,.14)!important;box-shadow:0 16px 34px rgba(111,91,145,.14)!important}
[data-testid="stPopoverBody"] *{color:#514666!important}
[data-testid="stPopoverBody"] button{background:linear-gradient(90deg,#FFF7F2,#F3ECFA)!important;color:#514666!important;border:1px solid rgba(126,111,171,.10)!important}

/* Force light mode surfaces */
html:has(.dfa-theme-dark) [data-testid="stAppViewContainer"],
html:has(.dfa-theme-dark) section.main,html:has(.dfa-theme-dark) [data-testid="stMainBlockContainer"]{background:#F7F4FA!important;color:#403751!important}
html:has(.dfa-theme-dark) [data-testid="stSidebar"]{background:linear-gradient(180deg,#F4E4EC 0%,#EEE8FA 50%,#E2F0F7 100%)!important}
html:has(.dfa-theme-dark) [data-testid="stSidebar"] *{color:#514865!important}

/* ===== LOGIN: keep artwork + form together and above the fold ===== */
body:has(.auth-page-marker) [data-testid="stSidebar"],
body:has(.auth-page-marker) .stHorizontalBlock:has(.dfa-topbar-brand){display:none!important}
body:has(.auth-page-marker) section.main,body:has(.auth-page-marker) [data-testid="stAppViewContainer"] .main,
body:has(.auth-page-marker) [data-testid="stMain"]{margin-left:0!important;width:100%!important}
body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{width:100%!important;max-width:none!important;padding:0 28px 12px!important;margin:0!important}
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{
  min-height:100vh!important;height:100vh!important;overflow:hidden!important;
  background:linear-gradient(135deg,#AFCDF2 0%,#C8C6F1 45%,#DDA7E5 100%)!important;
}
body:has(.auth-page-marker) .login-reference{height:100vh!important;min-height:100vh!important;padding:6px 0 8px!important;overflow:hidden!important}
body:has(.auth-page-marker) .login-reference-header{max-width:1380px!important;width:100%!important;height:58px!important;margin:0 auto 5px!important}
body:has(.auth-page-marker) .login-reference>.stHorizontalBlock{
  width:100%!important;max-width:1380px!important;height:calc(100vh - 82px)!important;min-height:0!important;
  margin:0 auto!important;display:flex!important;align-items:stretch!important;gap:24px!important;
}
body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:first-child{
  flex:1.12 1 0!important;min-width:0!important;height:100%!important;min-height:0!important;padding:0!important;
}
body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2){
  flex:.88 1 0!important;min-width:390px!important;height:100%!important;min-height:0!important;
  padding:26px 42px!important;border-radius:30px!important;box-sizing:border-box!important;
  background:rgba(245,243,255,.50)!important;border:1px solid rgba(255,255,255,.70)!important;
  box-shadow:0 24px 65px rgba(75,63,137,.16),inset 0 1px 0 rgba(255,255,255,.68)!important;
  backdrop-filter:blur(22px)!important;-webkit-backdrop-filter:blur(22px)!important;
  overflow:hidden!important;
}
/* Artwork is always visible and fills the left column */
body:has(.auth-page-marker) .login-reference-art{display:block!important;width:100%!important;height:100%!important;min-height:0!important;position:relative!important;overflow:hidden!important}
body:has(.auth-page-marker) .ribbon-one{left:-190px!important;top:145px!important;width:820px!important}
body:has(.auth-page-marker) .ribbon-two{left:80px!important;top:-70px!important;width:760px!important}
body:has(.auth-page-marker) .ribbon-three{left:-250px!important;top:470px!important;width:900px!important}
body:has(.auth-page-marker) .orb-large{left:135px!important;top:205px!important;width:245px!important;height:245px!important}
body:has(.auth-page-marker) .orb-medium{left:58px!important;top:85px!important;width:125px!important;height:125px!important}
body:has(.auth-page-marker) .orb-small-one{left:380px!important;top:215px!important;width:68px!important;height:68px!important}
body:has(.auth-page-marker) .orb-small-two{left:90px!important;top:445px!important;width:70px!important;height:70px!important}
body:has(.auth-page-marker) .orb-tiny{left:395px!important;top:500px!important;width:42px!important;height:42px!important}
body:has(.auth-page-marker) .platform{left:42px!important;bottom:58px!important;width:430px!important;height:88px!important}
body:has(.auth-page-marker) .art-caption{left:48px!important;bottom:21px!important}
/* Form starts near the top; no giant blank gap */
body:has(.auth-page-marker) .login-card-logo{margin:4px 0 7px!important;text-align:center!important}
body:has(.auth-page-marker) .login-card-logo img{width:58px!important;height:58px!important}
body:has(.auth-page-marker) .login-card-title{font-size:29px!important;line-height:1.12!important;margin:0!important;text-align:center!important;color:#2E285D!important}
body:has(.auth-page-marker) .login-card-subtitle{font-size:11px!important;margin:7px 0 17px!important;text-align:center!important;color:#6B6590!important}
body:has(.auth-page-marker) [data-testid="stTextInput"]{margin-bottom:9px!important}
body:has(.auth-page-marker) [data-testid="stTextInput"] input{height:48px!important;min-height:48px!important;border-radius:13px!important;background:#FFFEFB!important;border:1px solid rgba(95,78,150,.16)!important;color:#3B3365!important;box-shadow:0 5px 14px rgba(82,70,139,.05)!important}
body:has(.auth-page-marker) .login-forgot{margin:-1px 2px 10px!important}
body:has(.auth-page-marker) .stFormSubmitButton button{height:48px!important;min-height:48px!important;border-radius:13px!important;background:linear-gradient(90deg,#5367F5,#8654F4,#D65CE5)!important;color:#FFF!important;border:0!important;box-shadow:0 12px 24px rgba(89,79,212,.22)!important}
/* Guest button: definitely not black */
body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2) .stButton>button{
  height:48px!important;min-height:48px!important;border-radius:13px!important;
  background:linear-gradient(135deg,rgba(255,255,255,.62),rgba(246,232,249,.62))!important;
  color:#392A79!important;border:1px solid rgba(117,91,227,.42)!important;
  box-shadow:0 5px 14px rgba(82,70,139,.06)!important;
}
body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2) .stButton>button:hover{
  background:linear-gradient(135deg,#F4DCE7,#E4DBF6,#DCEFF6)!important;
  color:#392A79!important;box-shadow:0 0 0 3px rgba(117,91,227,.12),0 9px 20px rgba(82,70,139,.10)!important;
}
body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2) .stButton>button *{color:#392A79!important}
body:has(.auth-page-marker) .login-or{margin:12px 0 10px!important}
body:has(.auth-page-marker) .login-signup{margin-top:12px!important}
body:has(.auth-page-marker) .login-demo{margin-top:8px!important}
body:has(.auth-page-marker) .login-security{position:fixed!important;left:0!important;right:0!important;bottom:6px!important;z-index:20!important;margin:0!important;pointer-events:none!important}

/* Responsive */
@media(max-width:1050px){:root{--dream-rail:210px}.login-reference>.stHorizontalBlock>div:nth-child(2){min-width:360px!important;padding:24px 30px!important}.orb-large{left:105px!important}.platform{left:20px!important;width:380px!important}}
@media(max-width:760px){
 body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{padding:0 14px 14px!important}
 body:has(.auth-page-marker) .login-reference{height:auto!important;min-height:100vh!important;overflow:auto!important}
 body:has(.auth-page-marker) .login-reference>.stHorizontalBlock{height:auto!important;display:block!important}
 body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:first-child{height:320px!important;margin-bottom:14px!important}
 body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2){height:auto!important;min-width:0!important;padding:24px 20px!important;margin-bottom:12px!important}
}
</style>
""", unsafe_allow_html=True)


# ---------- FINAL VISUAL FIX ----------
FINAL_VISUAL_FIX = r"""
<style>
:root{--df-rail:236px;--df-nav:68px}
html,body,[data-testid="stAppViewContainer"],[data-testid="stApp"],[data-testid="stMainBlockContainer"],section.main,[data-testid="stMain"]{background:#F7F3FA!important;color:#403653!important}
[data-testid="stSidebar"]{display:block!important;position:fixed!important;left:0!important;top:0!important;bottom:0!important;width:var(--df-rail)!important;min-width:var(--df-rail)!important;max-width:var(--df-rail)!important;height:100vh!important;z-index:50000!important;overflow-y:auto!important;background:linear-gradient(180deg,#F4E4EC 0%,#EEE8FA 52%,#E2F0F7 100%)!important;border-right:1px solid rgba(126,111,171,.14)!important;box-shadow:8px 0 26px rgba(111,91,145,.08)!important}
[data-testid="stSidebar"]>div:first-child{height:100%!important;padding:8px 12px 18px!important}
[data-testid="stSidebarCollapseButton"],button[aria-label="Collapse sidebar"],button[aria-label="Expand sidebar"]{display:none!important}
.sidebar-brand{margin-top:0!important;padding:6px 9px 13px!important;margin-bottom:5px!important}.side-label{margin:8px 9px 4px!important}
[data-testid="stSidebar"] .stButton>button{width:100%!important;min-height:36px!important;height:36px!important;margin:2px 0!important;padding:5px 10px!important;border-radius:11px!important;background:rgba(255,255,255,.30)!important;border:1px solid rgba(126,111,171,.08)!important;color:#4A4263!important;box-shadow:none!important;font-size:11px!important;font-weight:800!important;transition:all .16s ease!important}
[data-testid="stSidebar"] .stButton>button:hover{background:linear-gradient(90deg,#F3D8E4,#E3DCF7,#DDEFF6)!important;border-color:rgba(126,111,171,.30)!important;box-shadow:0 0 0 3px rgba(217,138,167,.13),0 8px 18px rgba(111,91,145,.10)!important;transform:translateX(2px)!important}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{background:linear-gradient(90deg,#F0CBDC,#DED6F5,#D5EAF4)!important;border-color:rgba(255,255,255,.82)!important;color:#433852!important;box-shadow:inset 3px 0 #D98AA7,0 7px 18px rgba(111,91,145,.10)!important}
[data-testid="stSidebar"] .stButton>button *{color:#4A4263!important}.side-note{margin-top:7px!important;padding-top:8px!important;color:#81768B!important}
section.main,[data-testid="stAppViewContainer"] .main,[data-testid="stMain"]{margin-left:var(--df-rail)!important;width:calc(100% - var(--df-rail))!important;min-width:0!important;box-sizing:border-box!important}
[data-testid="stMainBlockContainer"]{width:100%!important;max-width:none!important;margin:0!important;padding:0 34px 58px!important;box-sizing:border-box!important}
.stHorizontalBlock:has(.dfa-topbar-brand){position:sticky!important;top:0!important;z-index:49000!important;width:calc(100% + 68px)!important;margin:0 -34px 24px!important;padding:0 24px!important;min-height:var(--df-nav)!important;box-sizing:border-box!important;background:linear-gradient(90deg,#F4E4EC 0%,#EEE8FA 52%,#E2F0F7 100%)!important;border-bottom:1px solid rgba(126,111,171,.14)!important;box-shadow:0 7px 22px rgba(111,91,145,.08)!important;backdrop-filter:blur(18px)!important}
.stHorizontalBlock:has(.dfa-topbar-brand)>div{min-width:0!important;display:flex!important;align-items:center!important}.dfa-topbar-brand{height:68px!important;display:flex!important;align-items:center!important;gap:10px!important;white-space:nowrap!important}.dfa-topbar-brand img{width:38px!important;height:38px!important;border-radius:12px!important}.dfa-topbar-brand strong{font-size:14px!important;color:#403653!important}.dfa-topbar-brand span{font-size:8px!important;color:#81758E!important;letter-spacing:1.1px!important}
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton,.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]{width:100%!important}.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button,.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button{width:100%!important;min-height:38px!important;height:38px!important;border-radius:12px!important;padding:4px 8px!important;font-size:10px!important;font-weight:850!important;white-space:nowrap!important;overflow:visible!important;background:rgba(255,255,255,.34)!important;color:#514665!important;border:1px solid rgba(126,111,171,.14)!important;box-shadow:0 4px 12px rgba(111,91,145,.05)!important;transition:all .16s ease!important}
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button:hover,.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button:hover{background:linear-gradient(135deg,#F3D8E4,#E2D8F5,#DCEEF5)!important;border-color:rgba(126,111,171,.34)!important;box-shadow:0 0 0 3px rgba(217,138,167,.16),0 10px 22px rgba(111,91,145,.12)!important;transform:translateY(-1px)!important}
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button:focus-visible,.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button:focus-visible{outline:3px solid rgba(126,111,171,.18)!important;outline-offset:3px!important}
[data-testid="stPopoverBody"]{background:#FFF9F5!important;color:#514665!important;border:1px solid rgba(126,111,171,.14)!important;border-radius:14px!important;box-shadow:0 16px 34px rgba(111,91,145,.14)!important}[data-testid="stPopoverBody"] *{color:#514665!important}[data-testid="stPopoverBody"] button{background:linear-gradient(90deg,#FFF7F2,#F3ECFA)!important;color:#514665!important;border:1px solid rgba(126,111,171,.10)!important;border-radius:10px!important}[data-testid="stPopoverBody"] button:hover{background:linear-gradient(90deg,#F7D9E5,#E7E0F7,#DDEEF7)!important}
/* Force light appearance even if an old theme marker exists. */
html:has(.dfa-theme-dark),html:has(.dfa-theme-dark) body,html:has(.dfa-theme-dark) [data-testid="stAppViewContainer"],html:has(.dfa-theme-dark) [data-testid="stMainBlockContainer"],html:has(.dfa-theme-dark) section.main{background:#F7F3FA!important;color:#403653!important}
html:has(.dfa-theme-dark) [data-testid="stSidebar"]{background:linear-gradient(180deg,#F4E4EC 0%,#EEE8FA 52%,#E2F0F7 100%)!important}html:has(.dfa-theme-dark) [data-testid="stSidebar"] *{color:#4A4263!important}
/* Login */
body:has(.auth-page-marker) [data-testid="stSidebar"],body:has(.auth-page-marker) .stHorizontalBlock:has(.dfa-topbar-brand){display:none!important}body:has(.auth-page-marker) section.main,body:has(.auth-page-marker) [data-testid="stAppViewContainer"] .main,body:has(.auth-page-marker) [data-testid="stMain"]{margin-left:0!important;width:100%!important}body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{width:100%!important;max-width:none!important;padding:0 30px 8px!important;margin:0!important}body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{min-height:100vh!important;height:100vh!important;overflow:hidden!important;background:linear-gradient(135deg,#AFCDF2 0%,#C7C7F2 43%,#D7B4ED 72%,#E2A7E8 100%)!important}
body:has(.auth-page-marker) .login-reference{height:100vh!important;min-height:100vh!important;padding:5px 0 7px!important;overflow:hidden!important}body:has(.auth-page-marker) .login-reference-header{width:100%!important;max-width:1380px!important;height:58px!important;margin:0 auto 3px!important}body:has(.auth-page-marker) .login-reference>.stHorizontalBlock{width:100%!important;max-width:1380px!important;height:calc(100vh - 76px)!important;min-height:0!important;margin:0 auto!important;display:flex!important;align-items:stretch!important;gap:22px!important}
body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:first-child{flex:1.10 1 0!important;min-width:0!important;height:100%!important;min-height:0!important;padding:0!important}body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2){flex:.90 1 0!important;min-width:400px!important;height:100%!important;min-height:0!important;padding:30px 44px!important;box-sizing:border-box!important;border-radius:30px!important;background:rgba(245,243,255,.52)!important;border:1px solid rgba(255,255,255,.74)!important;box-shadow:0 22px 58px rgba(75,63,137,.16),inset 0 1px 0 rgba(255,255,255,.70)!important;backdrop-filter:blur(22px)!important;-webkit-backdrop-filter:blur(22px)!important;overflow:hidden!important;display:flex!important;flex-direction:column!important;justify-content:flex-start!important}
body:has(.auth-page-marker) .login-reference-art{width:100%!important;height:100%!important;min-height:0!important;position:relative!important;display:block!important;overflow:hidden!important}.login-reference-header *{color:#2F285C!important}.login-reference-brand img{width:50px!important;height:50px!important}.login-reference-brand strong{font-size:18px!important}.login-reference-brand span{font-size:9px!important}.login-about{background:rgba(255,255,255,.30)!important;color:#30285D!important}
body:has(.auth-page-marker) .ribbon-one{left:-205px!important;top:155px!important;width:820px!important}body:has(.auth-page-marker) .ribbon-two{left:80px!important;top:-75px!important;width:760px!important}body:has(.auth-page-marker) .ribbon-three{left:-250px!important;top:455px!important;width:900px!important}body:has(.auth-page-marker) .orb-large{left:135px!important;top:205px!important;width:245px!important;height:245px!important}body:has(.auth-page-marker) .orb-medium{left:60px!important;top:82px!important;width:125px!important;height:125px!important}body:has(.auth-page-marker) .orb-small-one{left:382px!important;top:216px!important;width:68px!important;height:68px!important}body:has(.auth-page-marker) .orb-small-two{left:92px!important;top:445px!important;width:70px!important;height:70px!important}body:has(.auth-page-marker) .orb-tiny{left:398px!important;top:500px!important;width:42px!important;height:42px!important}body:has(.auth-page-marker) .platform{left:45px!important;bottom:58px!important;width:430px!important;height:88px!important}body:has(.auth-page-marker) .art-caption{left:50px!important;bottom:20px!important}
body:has(.auth-page-marker) .login-card-logo{margin:4px 0 8px!important;text-align:center!important}body:has(.auth-page-marker) .login-card-logo img{width:58px!important;height:58px!important}body:has(.auth-page-marker) .login-card-title{margin:0!important;text-align:center!important;font-size:29px!important;line-height:1.12!important;color:#2E285D!important}body:has(.auth-page-marker) .login-card-subtitle{margin:7px 0 20px!important;text-align:center!important;font-size:11px!important;color:#6B6590!important}
body:has(.auth-page-marker) [data-testid="stTextInput"]{margin-bottom:10px!important}body:has(.auth-page-marker) [data-testid="stTextInput"] input{height:48px!important;min-height:48px!important;width:100%!important;border-radius:13px!important;background:rgba(255,255,255,.92)!important;border:1px solid rgba(95,78,150,.16)!important;color:#3B3365!important;box-shadow:0 5px 14px rgba(82,70,139,.05)!important;padding:0 15px!important}body:has(.auth-page-marker) [data-testid="stTextInput"] input::placeholder{color:#A09CB6!important}body:has(.auth-page-marker) .login-forgot{margin:-1px 2px 11px!important;text-align:right!important;color:#604FC2!important;font-size:10px!important;font-weight:800!important}
body:has(.auth-page-marker) .stFormSubmitButton button{height:48px!important;min-height:48px!important;border-radius:13px!important;background:linear-gradient(90deg,#5367F5,#8654F4,#D65CE5)!important;color:#FFF!important;border:0!important;box-shadow:0 12px 24px rgba(89,79,212,.22)!important;font-weight:850!important}body:has(.auth-page-marker) .stFormSubmitButton button *{color:#FFF!important}
body:has(.auth-page-marker) .login-or{margin:13px 0 10px!important}body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2) #guest_login button,body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2) .stButton>button{height:48px!important;min-height:48px!important;border-radius:13px!important;background:linear-gradient(135deg,#FFF5F8,#F1EBFA,#EAF6FB)!important;color:#4B3B78!important;border:1px solid rgba(117,91,227,.35)!important;box-shadow:0 5px 14px rgba(82,70,139,.06)!important}body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2) #guest_login button *,body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2) .stButton>button *{color:#4B3B78!important}body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2) #guest_login button:hover,body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2) .stButton>button:hover{background:linear-gradient(135deg,#F4DCE7,#E4DBF6,#DCEFF6)!important;box-shadow:0 0 0 3px rgba(117,91,227,.12),0 9px 20px rgba(82,70,139,.10)!important}
body:has(.auth-page-marker) .login-signup{margin-top:13px!important;text-align:center!important;color:#6F688A!important;font-size:10px!important}body:has(.auth-page-marker) .login-demo{margin-top:7px!important;text-align:center!important;color:#7A7392!important;font-size:9px!important;background:rgba(255,255,255,.22)!important;border-radius:10px!important;padding:7px!important}body:has(.auth-page-marker) .login-security{position:fixed!important;left:0!important;right:0!important;bottom:6px!important;z-index:20!important;margin:0!important;pointer-events:none!important;color:#30275E!important}
/* remove any black-looking Streamlit defaults inside the login */
body:has(.auth-page-marker) button,body:has(.auth-page-marker) input,body:has(.auth-page-marker) textarea,body:has(.auth-page-marker) [data-baseweb="select"]>div{color:#4B3B78!important;background-color:#FFF9F5!important}body:has(.auth-page-marker) .stFormSubmitButton button{background:linear-gradient(90deg,#5367F5,#8654F4,#D65CE5)!important;color:#FFF!important}body:has(.auth-page-marker) #guest_login button{background:linear-gradient(135deg,#FFF5F8,#F1EBFA,#EAF6FB)!important;color:#4B3B78!important}
@media(max-width:1050px){:root{--df-rail:210px}[data-testid="stSidebar"]{width:var(--df-rail)!important;min-width:var(--df-rail)!important;max-width:var(--df-rail)!important}section.main,[data-testid="stAppViewContainer"] .main,[data-testid="stMain"]{margin-left:var(--df-rail)!important;width:calc(100% - var(--df-rail))!important}.login-reference>.stHorizontalBlock>div:nth-child(2){min-width:360px!important;padding:26px 30px!important}.orb-large{left:105px!important}.platform{left:20px!important;width:380px!important}}
@media(max-width:760px){body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{padding:0 14px 14px!important}body:has(.auth-page-marker) .login-reference{height:auto!important;min-height:100vh!important;overflow:auto!important}body:has(.auth-page-marker) .login-reference>.stHorizontalBlock{height:auto!important;display:block!important}body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:first-child{height:320px!important;margin-bottom:14px!important}body:has(.auth-page-marker) .login-reference>.stHorizontalBlock>div:nth-child(2){height:auto!important;min-width:0!important;padding:24px 20px!important;margin-bottom:12px!important}}
</style>

"""
st.markdown(FINAL_VISUAL_FIX, unsafe_allow_html=True)


# ---------- FINAL REFERENCE LOGIN OVERRIDE ----------
REFERENCE_LOGIN_CSS = r"""
<style>
/* ===== LIGHT-ONLY DREAM FORGE SHELL ===== */
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"],
[data-testid="stMainBlockContainer"], section.main, [data-testid="stMain"] {
  background:#F7F3FA !important;
  color:#403653 !important;
}
/* Never allow Streamlit's dark defaults to leak into the app */
button, [data-testid="stPopover"] > button, input, textarea,
[data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"] {
  color:#514665 !important;
  background:#FFF9F5 !important;
  border-color:rgba(126,111,171,.16) !important;
}
button:hover, [data-testid="stPopover"] > button:hover {
  background:linear-gradient(90deg,#F6E2EA,#ECE5F8,#E5F3F8) !important;
  color:#493D63 !important;
}
/* Guest button can never become black */
#guest_login button, #guest_login button:hover {
  background:linear-gradient(135deg,#FFF6F9 0%,#F2ECFA 52%,#EAF7FB 100%) !important;
  color:#4B3B78 !important;
  border:1px solid rgba(117,91,227,.34) !important;
  box-shadow:0 7px 18px rgba(82,70,139,.08),0 0 0 1px rgba(255,255,255,.55) inset !important;
}
#guest_login button *, #guest_login button:hover * { color:#4B3B78 !important; }

/* ===== REFERENCE LOGIN: EXACT ABOVE-THE-FOLD COMPOSITION ===== */
body:has(.auth-page-marker) [data-testid="stSidebar"],
body:has(.auth-page-marker) .stHorizontalBlock:has(.dfa-topbar-brand) { display:none !important; }
body:has(.auth-page-marker) section.main,
body:has(.auth-page-marker) [data-testid="stAppViewContainer"] .main,
body:has(.auth-page-marker) [data-testid="stMain"] {
  margin-left:0 !important;
  width:100% !important;
}
body:has(.auth-page-marker) [data-testid="stMainBlockContainer"] {
  width:100% !important;
  max-width:none !important;
  margin:0 !important;
  padding:0 34px 8px !important;
}
body:has(.auth-page-marker) [data-testid="stAppViewContainer"] {
  height:100vh !important;
  min-height:100vh !important;
  overflow:hidden !important;
  background:linear-gradient(135deg,#A9CDF5 0%,#B8C7F0 36%,#D2B7F0 69%,#E4A8E9 100%) !important;
}
body:has(.auth-page-marker) .login-reference {
  width:100% !important;
  height:100vh !important;
  min-height:100vh !important;
  padding:0 !important;
  margin:0 !important;
  overflow:hidden !important;
  position:relative !important;
}
body:has(.auth-page-marker) .login-reference-header {
  height:68px !important;
  width:100% !important;
  max-width:none !important;
  margin:0 !important;
  padding:4px 8px 0 !important;
  display:flex !important;
  align-items:center !important;
  justify-content:space-between !important;
  box-sizing:border-box !important;
}
body:has(.auth-page-marker) .login-reference-brand { gap:12px !important; }
body:has(.auth-page-marker) .login-reference-brand img {
  width:50px !important;height:50px !important;object-fit:contain !important;
}
body:has(.auth-page-marker) .login-reference-brand strong {
  font-size:18px !important;letter-spacing:1.2px !important;color:#26215A !important;
}
body:has(.auth-page-marker) .login-reference-brand span {
  font-size:9px !important;letter-spacing:1.5px !important;color:#625B86 !important;
}
body:has(.auth-page-marker) .login-about {
  margin-right:6px !important;
  padding:9px 15px !important;
  border-radius:999px !important;
  background:rgba(255,255,255,.28) !important;
  border:1px solid rgba(255,255,255,.56) !important;
  color:#2D275D !important;
  box-shadow:0 6px 18px rgba(74,59,130,.08) !important;
}
/* Streamlit columns: force a true 2-column row immediately below the header */
body:has(.auth-page-marker) .login-reference > [data-testid="stHorizontalBlock"] {
  width:100% !important;
  max-width:1380px !important;
  height:calc(100vh - 76px) !important;
  min-height:0 !important;
  margin:0 auto !important;
  padding:0 !important;
  display:flex !important;
  flex-direction:row !important;
  align-items:stretch !important;
  gap:22px !important;
  overflow:visible !important;
}
body:has(.auth-page-marker) .login-reference > [data-testid="stHorizontalBlock"] > div:first-child {
  flex:1.08 1 0 !important;
  min-width:0 !important;
  height:100% !important;
  padding:0 !important;
  overflow:hidden !important;
}
body:has(.auth-page-marker) .login-reference > [data-testid="stHorizontalBlock"] > div:nth-child(2) {
  flex:.92 1 0 !important;
  min-width:410px !important;
  height:100% !important;
  padding:0 !important;
  overflow:hidden !important;
  border-radius:32px !important;
  background:rgba(247,245,255,.43) !important;
  border:1px solid rgba(255,255,255,.72) !important;
  box-shadow:0 24px 65px rgba(72,60,132,.16),inset 0 1px 0 rgba(255,255,255,.70) !important;
  backdrop-filter:blur(22px) !important;
  -webkit-backdrop-filter:blur(22px) !important;
}
/* Remove Streamlit's internal column padding */
body:has(.auth-page-marker) .login-reference > [data-testid="stHorizontalBlock"] > div > div {
  padding:0 !important;
  margin:0 !important;
}

/* Left artwork: same visual hierarchy as reference */
body:has(.auth-page-marker) .login-reference-art {
  width:100% !important;height:100% !important;min-height:0 !important;
  position:relative !important;overflow:hidden !important;background:transparent !important;
}
body:has(.auth-page-marker) .ribbon { opacity:.92 !important; }
body:has(.auth-page-marker) .ribbon-one { left:-205px !important;top:145px !important;width:850px !important; }
body:has(.auth-page-marker) .ribbon-two { left:75px !important;top:-78px !important;width:790px !important; }
body:has(.auth-page-marker) .ribbon-three { left:-260px !important;top:475px !important;width:930px !important; }
body:has(.auth-page-marker) .orb-large { left:150px !important;top:215px !important;width:245px !important;height:245px !important; }
body:has(.auth-page-marker) .orb-medium { left:72px !important;top:92px !important;width:126px !important;height:126px !important; }
body:has(.auth-page-marker) .orb-small-one { left:390px !important;top:225px !important;width:68px !important;height:68px !important; }
body:has(.auth-page-marker) .orb-small-two { left:96px !important;top:450px !important;width:70px !important;height:70px !important; }
body:has(.auth-page-marker) .orb-tiny { left:405px !important;top:505px !important;width:42px !important;height:42px !important; }
body:has(.auth-page-marker) .platform { left:58px !important;bottom:65px !important;width:430px !important;height:88px !important; }
body:has(.auth-page-marker) .art-caption { left:62px !important;bottom:27px !important; }

/* Right card: top-aligned, compact, no giant blank area */
body:has(.auth-page-marker) .login-card-logo {
  margin:36px 0 8px !important;text-align:center !important;
}
body:has(.auth-page-marker) .login-card-logo img { width:58px !important;height:58px !important; }
body:has(.auth-page-marker) .login-card-title {
  margin:0 !important;text-align:center !important;
  font-size:30px !important;line-height:1.12 !important;letter-spacing:-.7px !important;
  color:#2E285D !important;font-weight:900 !important;
}
body:has(.auth-page-marker) .login-card-subtitle {
  margin:8px 0 22px !important;text-align:center !important;
  font-size:11px !important;color:#6B6590 !important;
}
body:has(.auth-page-marker) .login-reference > [data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stTextInput"] {
  margin:0 0 10px !important;
}
body:has(.auth-page-marker) .login-reference > [data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stTextInput"] input {
  width:100% !important;height:50px !important;min-height:50px !important;
  border-radius:14px !important;background:#FFFEFB !important;
  border:1px solid rgba(95,78,150,.16) !important;color:#3B3365 !important;
  box-shadow:0 5px 14px rgba(82,70,139,.05) !important;padding:0 15px !important;
}
body:has(.auth-page-marker) .login-forgot {
  margin:0 2px 12px !important;text-align:right !important;
  font-size:10px !important;font-weight:800 !important;color:#604FC2 !important;
}
body:has(.auth-page-marker) .login-reference > [data-testid="stHorizontalBlock"] > div:nth-child(2) .stFormSubmitButton button {
  width:100% !important;height:50px !important;min-height:50px !important;
  border-radius:14px !important;
  background:linear-gradient(90deg,#5367F5,#8654F4,#D65CE5) !important;
  color:#FFF !important;border:0 !important;
  box-shadow:0 12px 24px rgba(89,79,212,.22) !important;
}
body:has(.auth-page-marker) .login-or {
  margin:14px 0 10px !important;display:flex !important;align-items:center !important;gap:10px !important;
}
body:has(.auth-page-marker) .login-reference > [data-testid="stHorizontalBlock"] > div:nth-child(2) #guest_login button {
  width:100% !important;height:48px !important;min-height:48px !important;
  border-radius:14px !important;
  background:linear-gradient(135deg,#FFF6F9,#F2ECFA,#EAF7FB) !important;
  color:#4B3B78 !important;border:1px solid rgba(117,91,227,.34) !important;
  box-shadow:0 7px 18px rgba(82,70,139,.08) !important;
}
body:has(.auth-page-marker) #guest_login button * { color:#4B3B78 !important; }
body:has(.auth-page-marker) .login-signup { margin-top:14px !important;text-align:center !important;color:#6F688A !important;font-size:10px !important; }
body:has(.auth-page-marker) .login-demo { margin-top:8px !important;text-align:center !important;color:#7A7392 !important;background:rgba(255,255,255,.25) !important;border-radius:10px !important;padding:7px !important;font-size:9px !important; }
body:has(.auth-page-marker) .login-security { position:fixed !important;left:0 !important;right:0 !important;bottom:6px !important;text-align:center !important;color:#30275E !important;font-size:10px !important;z-index:30 !important;pointer-events:none !important; }

/* ===== MAIN APP NAV: same pastel family as sidebar ===== */
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#F4E4EC 0%,#EEE8FA 50%,#E2F0F7 100%) !important;
}
.stHorizontalBlock:has(.dfa-topbar-brand) {
  background:linear-gradient(90deg,#F4E4EC 0%,#EEE8FA 50%,#E2F0F7 100%) !important;
}
/* Separate Library buttons; hover gets an outer box */
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton > button,
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"] > button {
  background:rgba(255,255,255,.34) !important;color:#514665 !important;
  border:1px solid rgba(126,111,171,.14) !important;
  box-shadow:0 4px 12px rgba(111,91,145,.05) !important;
}
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton > button:hover,
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"] > button:hover {
  background:linear-gradient(90deg,#F3D8E4,#E3DCF7,#DDEFF6) !important;
  border-color:rgba(126,111,171,.30) !important;
  box-shadow:0 0 0 3px rgba(217,138,167,.13),0 8px 18px rgba(111,91,145,.10) !important;
}
[data-testid="stPopoverBody"] { background:linear-gradient(180deg,#FFF8F4,#F1EBFA) !important;color:#514665 !important; }
[data-testid="stPopoverBody"] button { background:rgba(255,255,255,.55) !important;color:#514665 !important; }
[data-testid="stPopoverBody"] button:hover { background:linear-gradient(90deg,#F3D8E4,#E3DCF7,#DDEFF6) !important; }

/* No black anywhere in the normal application */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button,
[data-testid="stPopover"] > button, [data-testid="stPopoverBody"] button {
  color:#514665 !important;
}

@media(max-width:900px){
  body:has(.auth-page-marker) .login-reference-header{height:60px !important;padding:2px 5px 0 !important;}
  body:has(.auth-page-marker) .login-reference > [data-testid="stHorizontalBlock"]{height:calc(100vh - 68px) !important;gap:14px !important;}
  body:has(.auth-page-marker) .login-reference > [data-testid="stHorizontalBlock"] > div:nth-child(2){min-width:360px !important;padding:0 24px !important;}
  body:has(.auth-page-marker) .login-card-logo{margin-top:25px !important;}
}
@media(max-width:720px){
  body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{padding:0 14px 12px !important;}
  body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{overflow:auto !important;height:auto !important;}
  body:has(.auth-page-marker) .login-reference{height:auto !important;min-height:100vh !important;overflow:visible !important;}
  body:has(.auth-page-marker) .login-reference-header{height:58px !important;}
  body:has(.auth-page-marker) .login-reference > [data-testid="stHorizontalBlock"]{height:auto !important;display:block !important;}
  body:has(.auth-page-marker) .login-reference > [data-testid="stHorizontalBlock"] > div:first-child{height:320px !important;margin-bottom:14px !important;}
  body:has(.auth-page-marker) .login-reference > [data-testid="stHorizontalBlock"] > div:nth-child(2){height:auto !important;min-width:0 !important;padding:0 20px 20px !important;}
  body:has(.auth-page-marker) .login-card-logo{margin-top:24px !important;}
  body:has(.auth-page-marker) .login-security{position:static !important;margin:14px 0 !important;}
}
</style>
"""
st.markdown(REFERENCE_LOGIN_CSS, unsafe_allow_html=True)

FINAL_CLEAN_CSS = r"""
<style>
body:has(.auth-page-marker) [data-testid="stSidebar"],body:has(.auth-page-marker) .stHorizontalBlock:has(.dfa-topbar-brand){display:none!important}
body:has(.auth-page-marker) [data-testid="stAppViewContainer"] .main{margin-left:0!important;width:100%!important}
body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{max-width:none!important;width:100%!important;padding:0 22px!important;margin:0!important}
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{min-height:100vh!important;height:100vh!important;overflow:hidden!important;background:linear-gradient(135deg,#30206D 0%,#4B1EB6 30%,#263BD1 63%,#0E66C8 100%)!important;color:#fff!important}
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]:before{content:"";position:fixed;inset:-15%;pointer-events:none;background:radial-gradient(circle at 10% 65%,rgba(20,245,245,.55),transparent 25%),radial-gradient(circle at 78% 48%,rgba(194,244,255,.52),transparent 24%),radial-gradient(circle at 50% 95%,rgba(233,92,235,.45),transparent 28%),radial-gradient(circle at 20% 15%,rgba(210,95,255,.38),transparent 24%);filter:blur(12px)}
.login-clean{position:relative;z-index:2;min-height:100vh;height:100vh;padding:10px 0 12px;display:flex;flex-direction:column;align-items:center;overflow:hidden}.login-clean-header{width:min(1180px,96vw);height:48px;display:flex;align-items:center;justify-content:space-between;position:relative;z-index:3}.login-clean-brand{display:flex;align-items:center;gap:10px}.login-clean-brand img{width:40px;height:40px;object-fit:contain;filter:drop-shadow(0 5px 14px rgba(0,0,0,.16))}.login-clean-brand strong{font-size:16px;letter-spacing:1.6px;color:#fff;font-weight:950}.login-clean-brand span{display:block;font-size:8px;letter-spacing:1.2px;color:rgba(255,255,255,.72);margin-top:2px}.login-clean-about{font-size:10px;font-weight:800;color:#fff;padding:7px 13px;border:1px solid rgba(255,255,255,.38);background:rgba(255,255,255,.12);border-radius:999px;backdrop-filter:blur(10px)}
.login-clean > .stHorizontalBlock{width:min(100%,1180px)!important;flex:1;display:flex!important;align-items:flex-start!important;justify-content:center!important;margin:4px auto 0!important}.login-clean > .stHorizontalBlock > div:first-child,.login-clean > .stHorizontalBlock > div:last-child{display:block!important;flex:1 1 0!important;min-width:0!important}.login-clean > .stHorizontalBlock > div:nth-child(2){flex:0 1 640px!important;min-width:460px!important;padding:0 18px!important}.login-clean-marker{display:none!important}.login-clean > .stHorizontalBlock > div:nth-child(2):has(.login-clean-marker){background:rgba(255,255,255,.20)!important;border:1px solid rgba(255,255,255,.42)!important;border-radius:28px!important;box-shadow:0 24px 70px rgba(16,8,78,.30),inset 0 1px 0 rgba(255,255,255,.48)!important;backdrop-filter:blur(22px)!important;-webkit-backdrop-filter:blur(22px)!important;padding:26px 46px 20px!important;margin-top:4px!important}.login-clean-card-head{text-align:center}.login-clean-logo{width:54px;height:54px;margin:0 auto 7px;display:flex;align-items:center;justify-content:center}.login-clean-logo img{width:54px;height:54px;object-fit:contain;filter:drop-shadow(0 8px 14px rgba(0,0,0,.16))}.login-clean-title{font-size:28px;line-height:1.1;font-weight:950;color:#fff;letter-spacing:-.5px}.login-clean-subtitle{font-size:11px;color:rgba(255,255,255,.72);margin:5px 0 15px}
body:has(.auth-page-marker) [data-testid="stTextInput"]{margin-bottom:9px!important}body:has(.auth-page-marker) [data-testid="stTextInput"] input{height:48px!important;min-height:48px!important;border-radius:10px!important;border:1px solid rgba(255,255,255,.24)!important;background:rgba(222,240,255,.52)!important;color:#27204E!important;box-shadow:inset 0 1px 0 rgba(255,255,255,.5)!important}body:has(.auth-page-marker) [data-testid="stTextInput"] input::placeholder{color:#554A8A!important;opacity:1!important}.login-clean-row{display:flex;justify-content:space-between;align-items:center;color:rgba(255,255,255,.86);font-size:10px;margin:0 3px 10px}.login-clean-row b{color:#fff}.login-clean .stFormSubmitButton button{height:47px!important;min-height:47px!important;border-radius:9px!important;background:#5630D8!important;color:#fff!important;border:0!important;box-shadow:0 10px 22px rgba(33,16,117,.28)!important;font-size:15px!important;font-weight:800!important}.login-clean .stFormSubmitButton button *{color:#fff!important}.login-clean-or{display:flex;align-items:center;gap:10px;color:#fff;font-size:10px;margin:12px 0 9px}.login-clean-or span{height:1px;background:rgba(255,255,255,.35);flex:1}.login-clean .stButton>button{height:44px!important;min-height:44px!important;border-radius:10px!important;background:rgba(255,255,255,.14)!important;border:1px solid rgba(255,255,255,.55)!important;color:#fff!important;box-shadow:none!important;font-weight:750!important}.login-clean .stButton>button:hover{background:rgba(255,255,255,.24)!important;border-color:rgba(255,255,255,.78)!important;transform:none!important}.login-clean .stButton>button *{color:#fff!important}.login-clean-signup{text-align:center;color:rgba(255,255,255,.72);font-size:10px;margin-top:11px}.login-clean-signup b{color:#fff}.login-clean-demo{text-align:center;margin-top:7px;padding:6px;border-radius:9px;background:rgba(255,255,255,.10);color:rgba(255,255,255,.68);font-size:9px}.login-clean-demo b{color:#fff}.login-clean-demo span{margin:0 6px}.login-clean-security{font-size:9px;color:rgba(255,255,255,.68);text-align:center;margin-top:auto;padding:4px 0 0;position:relative;z-index:3}
@media(max-width:850px){body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{overflow:auto!important;height:auto!important;min-height:100vh!important}.login-clean{height:auto;min-height:100vh;overflow:visible}.login-clean-header{width:94vw}.login-clean > .stHorizontalBlock{display:block!important;flex:none!important}.login-clean > .stHorizontalBlock > div:first-child,.login-clean > .stHorizontalBlock > div:last-child{display:none!important}.login-clean > .stHorizontalBlock > div:nth-child(2){min-width:0!important;width:min(94vw,560px)!important;margin:12px auto!important;padding:24px 22px 20px!important}.login-clean-security{margin:8px 0 14px}}
</style>
"""
st.markdown(FINAL_CLEAN_CSS, unsafe_allow_html=True)

# ---------- FINAL USER POLISH: darker compact login + clean navbar ----------
FINAL_USER_POLISH = r"""
<style>
/* ---------- APPLICATION: slightly deeper pastel palette ---------- */
:root{--df-rail:228px;--df-nav:64px}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMainBlockContainer"],section.main,[data-testid="stMain"]{
  background:#eeeaf5!important;color:#3b3450!important;
}

/* Navbar: keep all existing actions, remove only the project logo/name area. */
.stHorizontalBlock:has(.dfa-topbar-brand){
  min-height:var(--df-nav)!important;height:var(--df-nav)!important;
  margin-top:-1px!important;margin-bottom:18px!important;
  padding:0 22px!important;
  background:linear-gradient(90deg,#ead9e4 0%,#e3def1 52%,#d8e8ef 100%)!important;
  border-bottom:1px solid rgba(86,68,116,.18)!important;
  box-shadow:0 6px 20px rgba(72,58,101,.10)!important;
}
.stHorizontalBlock:has(.dfa-topbar-brand)>div{min-height:var(--df-nav)!important;display:flex!important;align-items:center!important}
/* brand column is an invisible alignment spacer */
.stHorizontalBlock:has(.dfa-topbar-brand) .dfa-topbar-brand{display:none!important}
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button,
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button{
  height:38px!important;min-height:38px!important;border-radius:12px!important;
  background:rgba(255,255,255,.40)!important;color:#4a405d!important;
  border:1px solid rgba(91,73,120,.14)!important;
  box-shadow:0 4px 12px rgba(74,60,102,.06)!important;
  font-size:10px!important;font-weight:850!important;
}
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button:hover,
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button:hover{
  background:linear-gradient(135deg,#eecedc,#dcd5f0,#d2e9ef)!important;
  border-color:rgba(91,73,120,.32)!important;
  box-shadow:0 0 0 3px rgba(160,111,170,.13),0 9px 20px rgba(74,60,102,.11)!important;
  transform:translateY(-1px)!important;
}
[data-testid="stPopoverBody"]{background:#f8f2f8!important;color:#4a405d!important}
[data-testid="stPopoverBody"] *{color:#4a405d!important}
[data-testid="stPopoverBody"] button{background:linear-gradient(90deg,#f9edf0,#eee9f7)!important;color:#4a405d!important}

/* ---------- LOGIN: compact centered glass card, no giant top gap ---------- */
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{
  min-height:100vh!important;height:100vh!important;overflow:hidden!important;
  background:
    radial-gradient(circle at 9% 65%,rgba(42,230,232,.48),transparent 25%),
    radial-gradient(circle at 88% 34%,rgba(173,123,255,.42),transparent 25%),
    radial-gradient(circle at 52% 102%,rgba(242,91,215,.42),transparent 29%),
    linear-gradient(135deg,#24134f 0%,#34207e 34%,#263aa5 67%,#0875b7 100%)!important;
}
body:has(.auth-page-marker) [data-testid="stHeader"]{display:none!important}
body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{
  width:100%!important;max-width:none!important;margin:0!important;
  padding:0 18px 10px!important;box-sizing:border-box!important;
}
.login-clean{
  width:100%!important;height:100vh!important;min-height:100vh!important;
  padding:8px 0 8px!important;margin:0!important;
  display:flex!important;flex-direction:column!important;align-items:center!important;
  justify-content:flex-start!important;overflow:hidden!important;position:relative!important;
}
.login-clean:before,.login-clean:after{content:"";position:absolute;border-radius:50%;pointer-events:none;filter:blur(2px)}
.login-clean:before{width:430px;height:430px;left:-180px;top:24%;background:radial-gradient(circle,rgba(70,245,244,.34),rgba(70,245,244,0) 70%)}
.login-clean:after{width:520px;height:520px;right:-210px;top:14%;background:radial-gradient(circle,rgba(188,118,255,.30),rgba(188,118,255,0) 70%)}
.login-clean-header{
  width:min(1120px,94vw)!important;height:42px!important;min-height:42px!important;
  margin:0 auto 6px!important;display:flex!important;align-items:center!important;
  justify-content:space-between!important;z-index:5!important;
}
.login-clean-brand{gap:8px!important}.login-clean-brand img{width:34px!important;height:34px!important}
.login-clean-brand strong{font-size:14px!important;letter-spacing:1.5px!important;color:#fff!important}
.login-clean-brand span{font-size:7px!important;color:rgba(255,255,255,.70)!important}
.login-clean-about{font-size:9px!important;padding:6px 11px!important;background:rgba(255,255,255,.10)!important;color:#fff!important}
.login-clean > .stHorizontalBlock{
  width:min(100%,1120px)!important;max-width:1120px!important;
  flex:none!important;height:auto!important;min-height:0!important;
  display:flex!important;align-items:flex-start!important;justify-content:center!important;
  margin:4px auto 0!important;z-index:4!important;
}
.login-clean > .stHorizontalBlock > div:first-child,
.login-clean > .stHorizontalBlock > div:last-child{display:block!important;flex:1 1 0!important;min-width:0!important}
.login-clean > .stHorizontalBlock > div:nth-child(2){
  flex:0 1 560px!important;min-width:440px!important;width:560px!important;
  padding:0!important;margin:0 auto!important;
}
.login-clean > .stHorizontalBlock > div:nth-child(2):has(.login-clean-marker){
  padding:25px 40px 20px!important;margin:0 auto!important;
  background:linear-gradient(145deg,rgba(255,255,255,.27),rgba(228,224,255,.17))!important;
  border:1px solid rgba(255,255,255,.48)!important;border-radius:26px!important;
  box-shadow:0 26px 65px rgba(9,7,57,.34),inset 0 1px 0 rgba(255,255,255,.45)!important;
  backdrop-filter:blur(24px)!important;-webkit-backdrop-filter:blur(24px)!important;
  box-sizing:border-box!important;
}
.login-clean-card-head{text-align:center!important}.login-clean-logo{width:52px!important;height:52px!important;margin:0 auto 5px!important}
.login-clean-logo img{width:52px!important;height:52px!important}
.login-clean-title{font-size:27px!important;line-height:1.08!important;color:#fff!important;font-weight:900!important;letter-spacing:-.6px!important}
.login-clean-subtitle{font-size:10px!important;color:rgba(255,255,255,.74)!important;margin:5px 0 14px!important}
body:has(.auth-page-marker) [data-testid="stTextInput"]{margin-bottom:8px!important}
body:has(.auth-page-marker) [data-testid="stTextInput"] input{
  height:46px!important;min-height:46px!important;border-radius:11px!important;
  background:rgba(226,240,255,.72)!important;border:1px solid rgba(255,255,255,.28)!important;
  color:#251a50!important;box-shadow:inset 0 1px 0 rgba(255,255,255,.48),0 5px 13px rgba(8,7,58,.10)!important;
}
body:has(.auth-page-marker) [data-testid="stTextInput"] input::placeholder{color:#574b87!important}
.login-clean-row{font-size:9px!important;margin:0 2px 9px!important;color:rgba(255,255,255,.88)!important}.login-clean-row b{color:#fff!important}
.login-clean .stFormSubmitButton button{
  height:46px!important;min-height:46px!important;border-radius:10px!important;
  background:linear-gradient(90deg,#5930dc,#7541e8,#c34ddc)!important;color:#fff!important;
  box-shadow:0 10px 22px rgba(20,10,96,.28)!important;font-size:14px!important;
}
.login-clean-or{margin:10px 0 8px!important;font-size:9px!important;color:rgba(255,255,255,.86)!important}
.login-clean-or span{background:rgba(255,255,255,.30)!important}
.login-clean .stButton>button{
  height:43px!important;min-height:43px!important;border-radius:10px!important;
  background:linear-gradient(135deg,rgba(255,255,255,.23),rgba(216,230,255,.20))!important;
  border:1px solid rgba(255,255,255,.54)!important;color:#fff!important;
  box-shadow:0 7px 16px rgba(10,7,70,.12)!important;font-size:11px!important;
}
.login-clean .stButton>button:hover{background:linear-gradient(135deg,rgba(255,255,255,.32),rgba(221,224,255,.28))!important;box-shadow:0 0 0 3px rgba(255,255,255,.12),0 9px 20px rgba(10,7,70,.14)!important}
.login-clean .stButton>button *{color:#fff!important}
.login-clean-signup{font-size:9px!important;margin-top:9px!important;color:rgba(255,255,255,.70)!important}.login-clean-signup b{color:#fff!important}
.login-clean-demo{margin-top:6px!important;padding:5px!important;font-size:8px!important;background:rgba(255,255,255,.08)!important;color:rgba(255,255,255,.60)!important}
.login-clean-demo b{color:#fff!important}.login-clean-security{font-size:8px!important;color:rgba(255,255,255,.62)!important;margin-top:8px!important;padding:0!important}

@media(max-width:850px){
 body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{height:auto!important;min-height:100vh!important;overflow:auto!important}
 .login-clean{height:auto!important;min-height:100vh!important;overflow:visible!important;padding:8px 0 14px!important}
 .login-clean > .stHorizontalBlock{display:block!important;width:100%!important;margin-top:5px!important}
 .login-clean > .stHorizontalBlock > div:first-child,.login-clean > .stHorizontalBlock > div:last-child{display:none!important}
 .login-clean > .stHorizontalBlock > div:nth-child(2){width:min(94vw,560px)!important;min-width:0!important;margin:0 auto!important}
 .login-clean > .stHorizontalBlock > div:nth-child(2):has(.login-clean-marker){padding:24px 22px 18px!important}
}
</style>
"""
st.markdown(FINAL_USER_POLISH, unsafe_allow_html=True)


# ---------- FINAL VISUAL OVERRIDE: darker shell + redesigned login ----------
FINAL_VISUAL_OVERRIDE = r"""
<style>
/* ===== DARKER PASTEL APP SHELL ===== */
:root{--dream-rail:258px;--dream-nav:76px}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMainBlockContainer"],section.main,[data-testid="stMain"]{
  background:#e3deec!important;color:#37304d!important;
}
/* Permanent sidebar, lifted slightly like the reference */
[data-testid="stSidebar"]{
  width:var(--dream-rail)!important;min-width:var(--dream-rail)!important;max-width:var(--dream-rail)!important;
  top:0!important;bottom:0!important;height:100vh!important;
  background:linear-gradient(180deg,#ead8e3 0%,#ded8ee 48%,#d4e6ef 100%)!important;
  border-right:1px solid rgba(71,58,96,.16)!important;
  box-shadow:8px 0 30px rgba(62,49,88,.13)!important;
}
[data-testid="stSidebar"]>div:first-child{padding:12px 12px 20px!important}
.sidebar-brand{padding:4px 9px 14px!important;margin-bottom:8px!important;border-bottom-color:rgba(71,58,96,.14)!important}
.side-label{margin:9px 9px 4px!important;color:#76506a!important}
[data-testid="stSidebar"] .stButton>button{
  min-height:39px!important;height:39px!important;margin:3px 0!important;border-radius:12px!important;
  background:rgba(255,255,255,.24)!important;border:1px solid transparent!important;
  color:#4a405d!important;font-size:11px!important;font-weight:800!important;
  box-shadow:0 3px 9px rgba(71,58,96,.045)!important;
}
[data-testid="stSidebar"] .stButton>button:hover{
  background:linear-gradient(90deg,#e8c8d8,#ddd3ee,#d2e6ef)!important;
  border-color:rgba(255,255,255,.75)!important;
  box-shadow:0 0 0 3px rgba(113,86,139,.10),0 7px 16px rgba(71,58,96,.11)!important;
  transform:translateX(2px)!important;
}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{
  background:linear-gradient(90deg,#e4bdd1,#d5d1ee,#cce3ed)!important;
  border-color:rgba(255,255,255,.82)!important;
  box-shadow:inset 3px 0 #bb6f91,0 7px 17px rgba(71,58,96,.12)!important;
}
/* Main content leaves a clean fixed rail */
section.main,[data-testid="stAppViewContainer"] .main,[data-testid="stMain"]{
  margin-left:var(--dream-rail)!important;width:calc(100% - var(--dream-rail))!important;
}
[data-testid="stMainBlockContainer"]{padding:0 34px 54px!important}
/* Navbar exactly as a separate row, with no logo/name */
.stHorizontalBlock:has(.dfa-topbar-brand){
  position:sticky!important;top:0!important;z-index:49000!important;
  width:calc(100% + 68px)!important;margin:0 -34px 28px!important;
  min-height:var(--dream-nav)!important;height:var(--dream-nav)!important;
  padding:0 24px!important;box-sizing:border-box!important;
  background:linear-gradient(90deg,#e6d4df 0%,#dcd8eb 50%,#cfe2eb 100%)!important;
  border-bottom:1px solid rgba(71,58,96,.16)!important;
  box-shadow:0 8px 24px rgba(62,49,88,.10)!important;
  backdrop-filter:blur(18px)!important;
}
.stHorizontalBlock:has(.dfa-topbar-brand)>div{min-height:var(--dream-nav)!important;display:flex!important;align-items:center!important}
.stHorizontalBlock:has(.dfa-topbar-brand) .dfa-topbar-brand{display:none!important}
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button,
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button{
  min-height:48px!important;height:48px!important;border-radius:14px!important;
  background:rgba(255,250,252,.56)!important;color:#4b425d!important;
  border:1px solid rgba(79,65,105,.12)!important;
  box-shadow:0 5px 14px rgba(62,49,88,.07)!important;
  font-size:13px!important;font-weight:800!important;
  transition:all .16s ease!important;
}
.stHorizontalBlock:has(.dfa-topbar-brand) .stButton>button:hover,
.stHorizontalBlock:has(.dfa-topbar-brand) [data-testid="stPopover"]>button:hover{
  background:linear-gradient(135deg,#e7c5d7,#d8d0ed,#cbe3eb)!important;
  border-color:rgba(79,65,105,.28)!important;
  box-shadow:0 0 0 3px rgba(116,83,139,.12),0 10px 22px rgba(62,49,88,.13)!important;
  transform:translateY(-1px)!important;
}
[data-testid="stPopoverBody"]{background:#eee8f2!important;color:#4b425d!important}
[data-testid="stPopoverBody"] *{color:#4b425d!important}
[data-testid="stPopoverBody"] button{background:linear-gradient(90deg,#f1e1e7,#e5def0)!important;color:#4b425d!important}

/* ===== REDESIGNED LOGIN: compact, centered, no giant top blank ===== */
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{
  min-height:100vh!important;height:100vh!important;overflow:hidden!important;
  background:
    radial-gradient(circle at 8% 48%,rgba(39,211,224,.38),transparent 25%),
    radial-gradient(circle at 91% 32%,rgba(158,92,255,.38),transparent 28%),
    radial-gradient(circle at 50% 100%,rgba(229,75,194,.28),transparent 31%),
    linear-gradient(135deg,#241947 0%,#33216c 38%,#27358d 69%,#176e9e 100%)!important;
}
body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{padding:0 18px 8px!important;margin:0!important}
.login-clean{
  height:100vh!important;min-height:100vh!important;padding:6px 0!important;margin:0!important;
  display:flex!important;flex-direction:column!important;align-items:center!important;
  justify-content:flex-start!important;overflow:hidden!important;position:relative!important;
}
.login-clean-header{
  width:min(1080px,94vw)!important;height:40px!important;min-height:40px!important;
  margin:0 auto 3px!important;display:flex!important;align-items:center!important;
  justify-content:space-between!important;z-index:5!important;
}
.login-clean-brand img{width:32px!important;height:32px!important}
.login-clean-brand strong{font-size:13px!important;letter-spacing:1.5px!important;color:#fff!important}
.login-clean-brand span{font-size:7px!important;color:rgba(255,255,255,.68)!important}
.login-clean-about{font-size:8px!important;padding:6px 10px!important;border-radius:999px!important;background:rgba(255,255,255,.09)!important;color:#fff!important;border:1px solid rgba(255,255,255,.18)!important}
.login-clean> .stHorizontalBlock{
  width:min(540px,94vw)!important;max-width:540px!important;margin:2px auto 0!important;
  display:block!important;flex:none!important;z-index:4!important;
}
.login-clean> .stHorizontalBlock>div:first-child,.login-clean> .stHorizontalBlock>div:last-child{display:none!important}
.login-clean> .stHorizontalBlock>div:nth-child(2){width:100%!important;min-width:0!important;margin:0 auto!important;padding:0!important}
.login-clean> .stHorizontalBlock>div:nth-child(2):has(.login-clean-marker){
  padding:26px 34px 20px!important;border-radius:28px!important;
  background:linear-gradient(145deg,rgba(255,255,255,.25),rgba(181,201,255,.13),rgba(226,177,242,.15))!important;
  border:1px solid rgba(255,255,255,.36)!important;
  box-shadow:0 22px 55px rgba(9,6,45,.34),inset 0 1px 0 rgba(255,255,255,.42)!important;
  backdrop-filter:blur(25px)!important;-webkit-backdrop-filter:blur(25px)!important;
}
.login-clean-card-head{text-align:center!important}
.login-clean-logo{width:48px!important;height:48px!important;margin:0 auto 6px!important}
.login-clean-logo img{width:48px!important;height:48px!important}
.login-clean-title{font-size:25px!important;line-height:1.08!important;color:#fff!important;font-weight:900!important;letter-spacing:-.5px!important}
.login-clean-subtitle{font-size:10px!important;color:rgba(255,255,255,.72)!important;margin:5px 0 14px!important}
body:has(.auth-page-marker) [data-testid="stTextInput"]{margin-bottom:9px!important}
body:has(.auth-page-marker) [data-testid="stTextInput"] input{
  height:46px!important;min-height:46px!important;border-radius:12px!important;
  background:rgba(226,238,255,.82)!important;border:1px solid rgba(255,255,255,.30)!important;
  color:#271b52!important;box-shadow:inset 0 1px 0 rgba(255,255,255,.5),0 5px 14px rgba(8,7,58,.10)!important;
}
body:has(.auth-page-marker) [data-testid="stTextInput"] input::placeholder{color:#665b8b!important}
.login-clean-row{font-size:9px!important;margin:0 2px 10px!important;color:rgba(255,255,255,.84)!important}.login-clean-row b{color:#fff!important}
.login-clean .stFormSubmitButton button{height:46px!important;min-height:46px!important;border-radius:12px!important;background:linear-gradient(90deg,#6235df,#8747eb,#c64fd5)!important;color:#fff!important;box-shadow:0 10px 22px rgba(20,10,96,.28)!important;font-size:14px!important}
.login-clean-or{margin:10px 0 8px!important;font-size:9px!important;color:rgba(255,255,255,.82)!important}
.login-clean-or span{background:rgba(255,255,255,.27)!important}
.login-clean .stButton>button{height:44px!important;min-height:44px!important;border-radius:12px!important;background:rgba(255,255,255,.12)!important;border:1px solid rgba(255,255,255,.42)!important;color:#fff!important;box-shadow:0 7px 17px rgba(10,7,70,.12)!important;font-size:11px!important}
.login-clean .stButton>button:hover{background:rgba(255,255,255,.19)!important;box-shadow:0 0 0 3px rgba(255,255,255,.11),0 9px 20px rgba(10,7,70,.15)!important}
.login-clean .stButton>button *{color:#fff!important}
.login-clean-signup{font-size:9px!important;margin-top:9px!important;color:rgba(255,255,255,.68)!important}.login-clean-signup b{color:#fff!important}
.login-clean-demo{display:none!important}
.login-clean-security{font-size:8px!important;color:rgba(255,255,255,.58)!important;margin-top:7px!important}
@media(max-width:850px){
 body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{height:auto!important;min-height:100vh!important;overflow:auto!important}
 .login-clean{height:auto!important;min-height:100vh!important;overflow:visible!important;padding:5px 0 14px!important}
 .login-clean-header{height:36px!important;min-height:36px!important}
 .login-clean> .stHorizontalBlock{width:min(94vw,540px)!important;margin-top:2px!important}
 .login-clean> .stHorizontalBlock>div:nth-child(2):has(.login-clean-marker){padding:22px 20px 18px!important}
}
</style>
"""
st.markdown(FINAL_VISUAL_OVERRIDE, unsafe_allow_html=True)

# ===== V2 FLOATING LOGIN REDESIGN =====
# This override intentionally changes only the login screen.
st.markdown(r"""
<style>
/* V2 floating login: compact, centered, glassmorphic, no giant top gap */
body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{
  min-height:100vh!important;height:100vh!important;overflow:hidden!important;
  background:
    radial-gradient(circle at 12% 72%,rgba(26,221,232,.42),transparent 25%),
    radial-gradient(circle at 86% 26%,rgba(177,91,255,.38),transparent 27%),
    radial-gradient(circle at 52% 105%,rgba(236,75,211,.34),transparent 28%),
    linear-gradient(135deg,#24165d 0%,#3d1e96 35%,#253fc0 68%,#0871b7 100%)!important;
}
body:has(.auth-page-marker) [data-testid="stMainBlockContainer"]{
  width:100%!important;max-width:none!important;padding:0!important;margin:0!important;
}
body:has(.auth-page-marker) .login-clean{
  min-height:100vh!important;height:100vh!important;width:100%!important;
  padding:18px 22px 12px!important;display:flex!important;align-items:center!important;
  justify-content:center!important;position:relative!important;overflow:hidden!important;
}
body:has(.auth-page-marker) .login-clean:before,
body:has(.auth-page-marker) .login-clean:after{
  content:""!important;position:absolute!important;border-radius:50%!important;pointer-events:none!important;
}
body:has(.auth-page-marker) .login-clean:before{
  width:500px!important;height:500px!important;left:-210px!important;bottom:-190px!important;
  background:radial-gradient(circle,rgba(34,238,237,.38),transparent 67%)!important;
}
body:has(.auth-page-marker) .login-clean:after{
  width:560px!important;height:560px!important;right:-230px!important;top:-210px!important;
  background:radial-gradient(circle,rgba(202,111,255,.30),transparent 68%)!important;
}
body:has(.auth-page-marker) .login-clean-header{
  position:absolute!important;left:32px!important;right:32px!important;top:20px!important;
  width:auto!important;height:46px!important;z-index:10!important;
}
body:has(.auth-page-marker) .login-clean-brand strong{font-size:15px!important;letter-spacing:1.7px!important}
body:has(.auth-page-marker) .login-clean-brand span{font-size:8px!important}
body:has(.auth-page-marker) .login-clean-about{
  padding:8px 14px!important;border-radius:999px!important;background:rgba(255,255,255,.11)!important;
  border:1px solid rgba(255,255,255,.28)!important;color:#fff!important;
}
body:has(.auth-page-marker) .login-clean > .stHorizontalBlock{
  width:100%!important;max-width:520px!important;display:block!important;flex:none!important;
  margin:0!important;z-index:5!important;
}
body:has(.auth-page-marker) .login-clean > .stHorizontalBlock > div:first-child,
body:has(.auth-page-marker) .login-clean > .stHorizontalBlock > div:last-child{display:none!important}
body:has(.auth-page-marker) .login-clean > .stHorizontalBlock > div:nth-child(2){
  width:100%!important;min-width:0!important;padding:0!important;margin:0!important;
}
body:has(.auth-page-marker) .login-clean > .stHorizontalBlock > div:nth-child(2):has(.login-clean-marker){
  padding:34px 42px 30px!important;
  border-radius:30px!important;
  background:linear-gradient(145deg,rgba(255,255,255,.25),rgba(205,226,255,.13))!important;
  border:1px solid rgba(255,255,255,.38)!important;
  box-shadow:0 30px 90px rgba(9,5,63,.42),0 0 0 1px rgba(255,255,255,.07) inset,0 0 60px rgba(119,82,255,.13)!important;
  backdrop-filter:blur(24px)!important;-webkit-backdrop-filter:blur(24px)!important;
  animation:dfaFloat 5s ease-in-out infinite!important;
}
body:has(.auth-page-marker) .login-clean-card-head{margin-bottom:4px!important}
body:has(.auth-page-marker) .login-clean-logo{
  width:58px!important;height:58px!important;margin:0 auto 10px!important;
  padding:7px!important;border-radius:18px!important;
  background:rgba(255,255,255,.16)!important;border:1px solid rgba(255,255,255,.25)!important;
}
body:has(.auth-page-marker) .login-clean-logo img{width:48px!important;height:48px!important;filter:drop-shadow(0 7px 14px rgba(21,8,80,.35))!important}
body:has(.auth-page-marker) .login-clean-title{
  font-size:30px!important;line-height:1.08!important;letter-spacing:-.8px!important;color:#fff!important;font-weight:900!important;
}
body:has(.auth-page-marker) .login-clean-subtitle{font-size:11px!important;color:rgba(255,255,255,.76)!important;margin:6px 0 22px!important}
body:has(.auth-page-marker) [data-testid="stTextInput"]{margin-bottom:12px!important}
body:has(.auth-page-marker) [data-testid="stTextInput"] input{
  height:50px!important;min-height:50px!important;border-radius:13px!important;
  background:rgba(231,244,255,.78)!important;border:1px solid rgba(255,255,255,.34)!important;
  color:#30245f!important;box-shadow:inset 0 1px 0 rgba(255,255,255,.72),0 7px 18px rgba(20,10,80,.08)!important;
}
body:has(.auth-page-marker) [data-testid="stTextInput"] input::placeholder{color:#66578f!important}
body:has(.auth-page-marker) .login-clean-row{margin:1px 3px 14px!important;font-size:10px!important;color:rgba(255,255,255,.84)!important}
body:has(.auth-page-marker) .login-clean-row b{color:#fff!important}
body:has(.auth-page-marker) .login-clean .stFormSubmitButton button{
  height:49px!important;min-height:49px!important;border-radius:13px!important;
  background:linear-gradient(100deg,#5c2fe0,#7440e8,#c34fd8)!important;color:#fff!important;border:0!important;
  box-shadow:0 13px 28px rgba(40,13,126,.32)!important;font-size:14px!important;font-weight:850!important;
}
body:has(.auth-page-marker) .login-clean-or{margin:17px 0 12px!important;color:rgba(255,255,255,.86)!important;font-size:10px!important}
body:has(.auth-page-marker) .login-clean-or span{background:rgba(255,255,255,.30)!important}
body:has(.auth-page-marker) .login-clean .stButton>button{
  height:48px!important;min-height:48px!important;border-radius:13px!important;
  background:rgba(255,255,255,.13)!important;border:1px solid rgba(255,255,255,.43)!important;
  color:#fff!important;box-shadow:0 8px 20px rgba(10,7,70,.12)!important;font-size:12px!important;font-weight:800!important;
}
body:has(.auth-page-marker) .login-clean .stButton>button:hover{
  background:rgba(255,255,255,.22)!important;border-color:rgba(255,255,255,.70)!important;
  transform:translateY(-1px)!important;
}
body:has(.auth-page-marker) .login-clean .stButton>button *{color:#fff!important}
body:has(.auth-page-marker) .login-clean-signup{margin-top:15px!important;color:rgba(255,255,255,.72)!important;font-size:10px!important}
body:has(.auth-page-marker) .login-clean-signup b{color:#fff!important}
body:has(.auth-page-marker) .login-clean-demo{display:none!important}
body:has(.auth-page-marker) .login-clean-security{
  position:absolute!important;bottom:14px!important;left:0!important;right:0!important;
  margin:0!important;color:rgba(255,255,255,.60)!important;font-size:8px!important;z-index:8!important;
}
@keyframes dfaFloat{0%,100%{transform:translateY(0)}50%{transform:translateY(-7px)}}
@media(max-width:850px){
 body:has(.auth-page-marker) .login-clean{padding:72px 18px 38px!important;overflow:auto!important;height:auto!important;min-height:100vh!important}
 body:has(.auth-page-marker) [data-testid="stAppViewContainer"]{height:auto!important;min-height:100vh!important;overflow:auto!important}
 body:has(.auth-page-marker) .login-clean-header{left:18px!important;right:18px!important;top:14px!important}
 body:has(.auth-page-marker) .login-clean > .stHorizontalBlock > div:nth-child(2):has(.login-clean-marker){padding:30px 24px 26px!important}
 body:has(.auth-page-marker) .login-clean-title{font-size:27px!important}
 body:has(.auth-page-marker) .login-clean-security{position:static!important;margin-top:16px!important}
}
</style>
""", unsafe_allow_html=True)



# ---------- FINAL SPACING OVERRIDE ----------
FINAL_SPACING_OVERRIDE = r"""
<style>
/* Give the navbar a small breathing gap from the permanent sidebar */
.stHorizontalBlock:has(.dfa-topbar-brand){
  width:calc(100% + 44px)!important;
  margin:0 -22px 28px!important;
}
/* Lift sidebar content slightly while keeping the sidebar permanently fixed */
[data-testid="stSidebar"]>div:first-child{
  padding-top:5px!important;
}
[data-testid="stSidebar"] .sidebar-brand{
  margin-top:-2px!important;
  padding-top:2px!important;
  margin-bottom:5px!important;
}
[data-testid="stSidebar"] .side-label{
  margin-top:5px!important;
  margin-bottom:3px!important;
}
[data-testid="stSidebar"] .stButton>button{
  margin-top:2px!important;
  margin-bottom:2px!important;
}
</style>
"""
st.markdown(FINAL_SPACING_OVERRIDE, unsafe_allow_html=True)

# ---------- Login removed: open directly into the workspace ----------
# ---------- Sticky navbar ----------
logo = base64.b64encode(ICON.read_bytes()).decode() if ICON.exists() else ""
display_name = st.session_state.username or "User"
initials = display_name[0].upper()

# The navbar contains only the Library destinations plus the account/settings menu.
nav_brand, nav_gallery, nav_history, nav_favorites, nav_collections, nav_user = st.columns(
    [0.20, 1.0, 1.0, 1.05, 1.08, 1.18], vertical_alignment="center"
)
with nav_brand:
    # Invisible marker keeps the sticky navbar CSS active without showing the project logo/name.
    st.markdown('<div class="dfa-topbar-brand" aria-hidden="true"></div>', unsafe_allow_html=True)

for slot, label, target in [
    (nav_gallery, "Gallery", "Gallery"),
    (nav_history, "History", "History"),
    (nav_favorites, "Favorites", "Favorites"),
    (nav_collections, "Collections", "Collections"),
]:
    with slot:
        if st.button(f"▣  {label}", key=f"top_library_{target}", use_container_width=True):
            st.session_state.page = target
            st.rerun()

with nav_user:
    with st.popover(f"👤 {display_name}", use_container_width=True):
        st.markdown(f'<div class="user-pop-head"><div class="user-avatar">{initials}</div><div><b>{display_name}</b><span>Signed in</span></div></div>', unsafe_allow_html=True)
        if st.button("⚙  Settings", use_container_width=True, key="usermenu_settings"):
            st.session_state.page = "Settings"; st.rerun()

# Theme marker lets the CSS switch without reloading the app.
st.markdown(f'<div class="dfa-theme-marker dfa-theme-{st.session_state.theme}"></div>', unsafe_allow_html=True)

# ---------- Permanent sidebar navigation ----------
nav_groups = [
    ("Studio", [("⌂", "Overview"), ("✦", "Generate"), ("⌁", "Prompt Lab"), ("✧", "Style Studio"), ("↔", "Image Transform"), ("✎", "Image Editor"), ("⚡", "Batch Studio")]),
    ("Analysis", [("◈", "Analytics"), ("⌘", "Database"), ("✺", "Gemini AI")]),
]
st.sidebar.markdown('<div class="sidebar-brand"><img src="data:image/svg+xml;base64,'+logo+'"><div><b>DREAM FORGE</b><span>Creative workspace</span></div></div>', unsafe_allow_html=True)
for group_name, items in nav_groups:
    st.sidebar.markdown(f'<div class="side-label">{group_name}</div>', unsafe_allow_html=True)
    for icon, target in items:
        active = st.session_state.page == target
        if st.sidebar.button(f"{icon}  {target}", key=f"side_{target.replace(' ','_')}", type="primary" if active else "secondary", use_container_width=True):
            if st.session_state.page != target:
                st.session_state.page = target
                st.rerun()
st.sidebar.markdown('<div class="side-note">Library is available from the top navigation.</div>', unsafe_allow_html=True)

def header(eyebrow,title,desc):
    st.markdown(
        f'<div class="dfa-animate"><div class="dfa-eyebrow">{eyebrow}</div>'
        f'<div class="dfa-title">{title}</div><div class="dfa-desc">{desc}</div></div>',
        unsafe_allow_html=True,
    )

def info_card(icon,title,body):
    st.markdown(
        f'<div class="dfa-card dfa-animate"><span class="dfa-pill">{icon}</span>'
        f'<h3>{title}</h3><p>{body}</p></div>',
        unsafe_allow_html=True,
    )

# ---------- Overview ----------
if st.session_state.page == "Overview":
    header(
        "THE CREATIVE COMMAND CENTER",
        "Make the idea real.",
        "Dream Forge AI gives you one focused place to imagine, refine, generate, organize, and revisit your visual work.",
    )
    st.markdown(
        """
        <div class="dfa-hero">
          <div style="font-size:10px;letter-spacing:2px;text-transform:uppercase;font-weight:900;color:#F2C8BC">
            DREAM FORGE AI
          </div>
          <h1>Imagine boldly.<br>Forge beautifully.</h1>
          <p>
            Start with a sentence, build a richer prompt, explore a visual direction,
            then keep every result in a searchable creative library.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Jump into a workflow")
    q=st.columns(4)
    for col,label,target in [
        (q[0],"✧ Create","Generate"),
        (q[1],"⌁ Prompt Lab","Prompt Lab"),
        (q[2],"◉ Style Studio","Style Studio"),
        (q[3],"▣ Open Library","Gallery"),
    ]:
        with col:
            if st.button(label,use_container_width=True):
                st.session_state.page=target
                st.rerun()

    rows=all_creations()
    total=len(rows)
    fav=sum(1 for r in rows if r[5])
    styles=len(set(r[3] for r in rows if r[3]))
    m=st.columns(4)
    with m[0]: st.metric("Creations",total,"Local")
    with m[1]: st.metric("Favorites",fav,"Curated")
    with m[2]: st.metric("Styles explored",styles,"Creative")
    with m[3]: st.metric("Gemini","Ready" if gemini_ready() else "Setup","AI")

    st.markdown("### Advanced studio features")
    a,b,c=st.columns(3)
    with a: info_card("AI","Prompt Intelligence","Expand rough concepts into structured prompts with mood, camera, light, material, composition, and atmosphere.")
    with b: info_card("FLOW","Batch Studio","Turn one concept into a multi-variant creative series with controlled variation axes.")
    with c: info_card("LIBRARY","Creative Memory","Search, favorite, organize, download, and revisit your creative history locally.")

# ---------- Generate ----------
elif st.session_state.page == "Generate":
    header("CREATE","Image Forge","Control the creative direction before you forge the final image.")
    st.session_state.prompt=st.text_area(
        "Creative brief",value=st.session_state.prompt,height=145,
        placeholder="A hidden botanical observatory above a quiet ocean at blue hour..."
    )
    a,b,c=st.columns(3)
    style=a.selectbox("Style",["Cinematic","Photorealistic","Fantasy","Editorial","Anime","Cyberpunk","Painterly","Minimal","3D Render","Cosmic"])
    ratio=b.selectbox("Aspect ratio",["1:1","16:9","9:16","4:3","3:4","3:2","2:3","21:9"])
    quality=c.selectbox("Quality",["1K","2K","4K"])
    d,e,f=st.columns(3)
    light=d.selectbox("Lighting",["Soft","Cinematic","Golden Hour","Moonlight","Neon","Dramatic","Studio"])
    mood=e.selectbox("Mood",["Dreamy","Epic","Calm","Mysterious","Warm","Energetic","Nostalgic"])
    camera=f.selectbox("Camera",["Natural","Wide Angle","Portrait","Close Up","Macro","Low Angle","Aerial"])
    with st.expander("Advanced controls"):
        x,y,z=st.columns(3)
        with x: negative=st.text_input("Avoid","blur, clutter, distortion, low detail")
        with y: detail=st.select_slider("Detail",["Clean","Balanced","Rich","Ultra"],value="Rich")
        with z: collection=st.selectbox("Save to",["All Creations","Concepts","Finals","Experiments"])
    if st.button("✦ Forge artwork",use_container_width=True):
        if not st.session_state.prompt.strip():
            st.warning("Write a creative brief first.")
        elif not gemini_ready():
            st.info("The studio is ready. Add HF_TOKEN to activate free image generation.")
        else:
            try:
                final=optimize_prompt(st.session_state.prompt,style,mood,light,camera,detail)
                if negative: final += "\nAvoid: "+negative
                data=generate_image(final, ratio, quality)
                filename="dream_"+uuid.uuid4().hex[:10]+".png"
                (IMAGES/filename).write_bytes(data)
                st.session_state.last_image=data
                st.session_state.last_filename=filename
                add_creation(st.session_state.prompt[:50],st.session_state.prompt,style,filename,collection)
                st.success("Artwork forged and saved to your library.")
            except Exception as exc:
                msg = str(exc)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower():
                    st.error(
                        "Free image generation is unavailable because your Hugging Face included inference credits are exhausted or the selected provider is unavailable. "
                        f"Model: {HF_IMAGE_MODEL}."
                    )
                elif "401" in msg or "403" in msg or "PERMISSION_DENIED" in msg:
                    st.error("Hugging Face image authentication failed. Add an HF_TOKEN with Inference Providers permission.")
                else:
                    st.error(f"Generation failed: {exc}")
    if st.session_state.last_image:
        st.markdown("### Latest creation")
        st.image(st.session_state.last_image,use_container_width=True)
        st.download_button("↓ Download image",st.session_state.last_image,file_name=st.session_state.last_filename or "dream_forge.png",mime="image/png",use_container_width=True)

# ---------- Prompt Lab ----------
elif st.session_state.page == "Prompt Lab":
    header("PROMPT INTELLIGENCE","Prompt Lab","Build high-quality prompts from a structured creative brief.")
    left,right=st.columns([1.1,.9])
    with left:
        raw=st.text_area("Raw idea",value=st.session_state.prompt,height=170,placeholder="A floating city made from glass, copper and gardens...")
        a,b=st.columns(2)
        pstyle=a.selectbox("Visual direction",["Cinematic","Editorial","Fantasy","Photorealistic","Anime","Concept Art"])
        plight=b.selectbox("Lighting",["Soft","Golden Hour","Moonlight","Neon","Volumetric","Studio"])
        c,d=st.columns(2)
        pmood=c.selectbox("Emotional tone",["Dreamy","Epic","Serene","Mysterious","Bold","Nostalgic"])
        pcamera=d.selectbox("Perspective",["Wide","Portrait","Close","Aerial","Low Angle","Macro"])
        if st.button("✦ Enhance prompt",use_container_width=True):
            if not raw.strip(): st.warning("Write an idea first.")
            elif not gemini_ready(): st.info("Prompt Lab works without a paid API; Gemini text enhancement is optional.")
            else:
                try:
                    st.session_state.enhanced=optimize_prompt(raw,pstyle,pmood,plight,pcamera,"Ultra")
                    st.session_state.prompt=raw
                    st.success("Prompt enhanced.")
                except Exception as exc:
                    st.error(f"Prompt enhancement failed: {exc}")
    with right:
        st.markdown("### Production prompt")
        if st.session_state.enhanced:
            st.text_area("Ready to use",st.session_state.enhanced,height=320)
            st.download_button("↓ Export prompt",st.session_state.enhanced,file_name="dream_forge_prompt.txt",mime="text/plain",use_container_width=True)
        else:
            info_card("⌁","Waiting for an idea","Enhance a rough concept and your production prompt will appear here.")

# ---------- Style Studio ----------
elif st.session_state.page == "Style Studio":
    header("VISUAL DIRECTION","Style Studio","Choose a visual identity before you build the final prompt.")
    styles=[
        ("Velvet Cinema","Rich shadows, soft highlights, cinematic depth, warm maroon accents."),
        ("Paper Dream","Cream paper texture, delicate grain, editorial composition, gentle light."),
        ("Moonlit Atelier","Moonlight, handcrafted materials, atmospheric depth, intimate framing."),
        ("Copper Future","Copper surfaces, warm reflections, futuristic architecture, polished detail."),
        ("Storybook Realism","Painterly atmosphere with believable materials and expressive detail."),
        ("Quiet Luxury","Minimal composition, tactile materials, refined editorial contrast."),
    ]
    cols=st.columns(3)
    for i,(name,desc) in enumerate(styles):
        with cols[i%3]:
            info_card("STYLE",name,desc)
            if st.button("Use "+name,key="use_style_"+str(i),use_container_width=True):
                st.session_state.prompt="Create a scene using the "+name+" visual direction: "
                st.session_state.page="Prompt Lab"
                st.rerun()

# ---------- Transform / Editor ----------
elif st.session_state.page in ("Image Transform","Image Editor"):
    title="Image Transform" if st.session_state.page=="Image Transform" else "Image Editor"
    header("VISUAL TOOLS",title,"Upload an image and describe the transformation you want.")
    upload=st.file_uploader("Upload image",type=["png","jpg","jpeg","webp"])
    instruction=st.text_area("Instruction",height=130,placeholder="Turn the background into a warm sunset while preserving the subject...")
    if upload:
        original=upload.getvalue()
        st.image(original,use_container_width=True)
        if st.button("✦ Apply transformation",use_container_width=True):
            if not gemini_ready():
                st.info("Add HF_TOKEN to activate free image transformation.")
            else:
                try:
                    edited = hf_client.image_to_image(
                        original,
                        prompt=instruction.strip(),
                        model=HF_EDIT_MODEL,
                    )
                    if edited is None:
                        raise RuntimeError("The image provider returned no edited image.")
                    out=io.BytesIO()
                    edited.save(out,format="PNG")
                    output=out.getvalue()
                    st.image(output,use_container_width=True)
                    st.download_button(
                        "↓ Download transformed image",
                        output,
                        file_name="dream_forge_transform.png",
                        mime="image/png",
                        use_container_width=True,
                    )
                except Exception as exc:
                    st.error(f"Transformation failed: {_auth_help(exc)}")
# ---------- Batch ----------
elif st.session_state.page == "Batch Studio":
    header("POWER WORKFLOW","Batch Studio","Turn one concept into a consistent family of creative variations.")
    base_prompt=st.text_area("Base concept",height=130,placeholder="A secret library beneath an ancient city...")
    count=st.slider("Variants",2,12,6)
    axes=st.multiselect("Variation axes",["Lighting","Camera","Weather","Palette","Time","Architecture","Mood"],default=["Lighting","Camera","Mood"])
    if st.button("⚡ Build batch plan",use_container_width=True):
        if not base_prompt.strip(): st.warning("Add a base concept first.")
        else:
            plan="\n".join(
                f"{i+1:02d}. {base_prompt} — variation {i+1}; change {', '.join(axes) or 'composition'}."
                for i in range(count)
            )
            st.session_state.batch_plan=plan
            st.success(f"{count} variants planned.")
    if st.session_state.get("batch_plan"):
        st.text_area("Batch plan",st.session_state.batch_plan,height=280)
        st.download_button("↓ Export batch plan",st.session_state.batch_plan,file_name="dream_forge_batch.txt",mime="text/plain",use_container_width=True)

# ---------- Gallery ----------
elif st.session_state.page == "Gallery":
    header("LIBRARY","Gallery","Search, filter, favorite, and download the work stored in your local creative library.")
    rows=all_creations()
    a,b,c=st.columns(3)
    show=a.selectbox("Show",["All","Favorites"])
    query=b.text_input("Search","")
    collection=c.selectbox("Collection",["All Creations","Concepts","Finals","Experiments"])
    filtered=[]
    for r in rows:
        if show=="Favorites" and not r[5]: continue
        if collection!="All Creations" and r[6]!=collection: continue
        if query and query.lower() not in (r[1]+" "+r[2]+" "+r[3]).lower(): continue
        filtered.append(r)
    if not filtered:
        info_card("▣","Your gallery is ready","Generate your first image and it will appear here automatically.")
    for r in filtered:
        rid,title,prompt,style,filename,fav,col,created=r
        left,right=st.columns([1.2,3])
        with left:
            if filename and (IMAGES/filename).exists():
                st.image(str(IMAGES/filename),use_container_width=True)
        with right:
            st.markdown(f"### {title or 'Untitled creation'}")
            st.caption(f"{style} · {created} · {col}")
            st.write(prompt)
            x,y=st.columns(2)
            with x:
                if st.button("♥ Unfavorite" if fav else "♡ Favorite",key=f"fav{rid}",use_container_width=True):
                    flip_favorite(rid); st.rerun()
            with y:
                if filename and (IMAGES/filename).exists():
                    st.download_button("↓ Download",(IMAGES/filename).read_bytes(),file_name=filename,mime="image/png",key=f"dl{rid}",use_container_width=True)
        st.divider()

# ---------- History ----------
elif st.session_state.page == "History":
    header("LIBRARY","History","Your creative trail, kept locally with prompts, styles, and timestamps.")
    rows=all_creations()
    if not rows: info_card("◷","No history yet","Your generated creations will appear here.")
    for r in rows:
        _,title,prompt,style,_,_,collection,created=r
        st.markdown(
            f'<div class="dfa-card" style="margin-bottom:10px"><span class="dfa-pill">{style}</span>'
            f'<h3>{title or "Untitled"}</h3><p>{prompt}</p><small>{created} · {collection}</small></div>',
            unsafe_allow_html=True,
        )

# ---------- Favorites ----------
elif st.session_state.page == "Favorites":
    header("LIBRARY","Favorites","Your strongest ideas in one focused shortlist.")
    rows=[r for r in all_creations() if r[5]]
    if not rows: info_card("♡","Nothing favorited yet","Favorite a creation from Gallery to build your shortlist.")
    for r in rows:
        st.markdown(f"**♥ {r[1] or 'Untitled'}** — {r[3]}  \n{r[2]}")

# ---------- Collections ----------
elif st.session_state.page == "Collections":
    header("LIBRARY","Collections","Separate concepts, finals, and experiments so your library stays intentional.")
    for name,desc in [
        ("Concepts","Early ideas and experiments."),
        ("Finals","Presentation-ready work."),
        ("Experiments","Unexpected directions and visual tests."),
    ]:
        count=sum(1 for r in all_creations() if r[6]==name)
        info_card("▤",name,f"{desc} {count} items currently assigned.")

# ---------- Analytics ----------
elif st.session_state.page == "Analytics":
    header("STUDIO INTELLIGENCE","Analytics","A lightweight creative dashboard based on your local library.")
    rows=all_creations()
    styles={}
    for r in rows: styles[r[3]]=styles.get(r[3],0)+1
    a,b,c,d=st.columns(4)
    with a: st.metric("Creations",len(rows))
    with b: st.metric("Favorites",sum(r[5] for r in rows))
    with c: st.metric("Styles",len(styles))
    with d: st.metric("Gemini","Ready" if gemini_ready() else "Setup")
    st.markdown("### Style mix")
    if styles:
        maxv=max(styles.values())
        for name,n in sorted(styles.items(),key=lambda x:x[1],reverse=True):
            st.progress(n/maxv,text=f"{name} · {n}")
    else:
        info_card("◈","Analytics will grow with your library","Generate a few creations to see your creative patterns.")

# ---------- Database ----------
elif st.session_state.page == "Database":
    header("SYSTEM LIBRARY", "Database", "Inspect the local creative records used by Dream Forge AI.")
    rows = all_creations()
    st.metric("Stored creations", len(rows))
    if rows:
        st.dataframe(
            [{"ID": r[0], "Title": r[1] or "Untitled", "Style": r[3], "Collection": r[6], "Created": r[7]} for r in rows],
            use_container_width=True,
            hide_index=True,
        )
    else:
        info_card("⌘", "Database is empty", "Generated creations will appear here automatically.")

# ---------- Gemini AI ----------
elif st.session_state.page == "Gemini AI":
    header("AI CONNECTION", "Gemini AI", "Check the configured Gemini connection and the models used by the studio.")
    a, b = st.columns(2)
    with a:
        if gemini_ready():
            st.success("Gemini is connected and ready.")
        else:
            st.info("Gemini is optional for browsing the application. Add GEMINI_API_KEY to enable AI actions.")
        st.markdown(f"**Text model**  \n`{TEXT_MODEL}`")
        st.markdown(f"**Free image model**  \n`{HF_IMAGE_MODEL}`")
    with b:
        info_card("✺", "What powers the studio", "Free image generation and image transformation use Hugging Face Inference Providers; Gemini text remains optional.")

# ---------- Settings ----------
elif st.session_state.page == "Settings":
    header("CONTROL CENTER","Settings","Personalize the studio, library behavior, creative defaults, and Gemini connection.")
    a,b,c,d=st.tabs(["✦ Creative","◉ Experience","▣ Library","🔌 Gemini"])
    with a:
        st.markdown("### Creative defaults")
        x,y,z=st.columns(3)
        with x: st.selectbox("Default style",["Cinematic","Photorealistic","Fantasy","Editorial","Anime","Minimal"])
        with y: st.selectbox("Default ratio",["1:1","16:9","9:16","4:3","3:4","21:9"])
        with z: st.selectbox("Default quality",["1K","2K","4K"])
        st.multiselect("Favorite moods",["Dreamy","Epic","Calm","Mysterious","Warm","Nostalgic"],default=["Dreamy","Epic"])
    with b:
        st.markdown("### Experience")
        st.caption(f"Current appearance: {st.session_state.theme.title()} mode. Use the account menu in the top bar to switch instantly.")
        st.toggle("Ambient animations",True)
        st.toggle("Auto-save creative history",True)
        st.toggle("Remember last prompt",True)
        st.toggle("Show advanced controls",False)
        st.selectbox("Workspace density",["Comfortable","Balanced","Compact"])
    with c:
        st.markdown("### Library behavior")
        st.selectbox("Default gallery layout",["Large cards","Compact grid","Timeline"])
        st.selectbox("Default sort",["Newest first","Oldest first","Title","Style"])
        st.multiselect("Visible metadata",["Prompt","Style","Date","Collection","Status"],default=["Prompt","Style","Date"])
        st.toggle("Favorites first",True)
        st.toggle("Confirm before removing",True)
    with d:
        st.markdown("### Free image connection")
        if gemini_ready():
            st.success(f"Connected · image {HF_IMAGE_MODEL}")
        else:
            st.warning("Hugging Face image generation is not connected.")
        st.code('set HF_TOKEN=YOUR_HUGGINGFACE_TOKEN\npython -m streamlit run app.py',language="bat")
        st.caption("Your Hugging Face token is read from the environment and is not stored in app.py.")

st.caption("Dream Forage AI · local creative workspace")

