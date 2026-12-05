# ============================================================
# RADIOLOGYAI - Plateforme intelligente de radiologie
# Streamlit + SQLite + RBAC + VGG16 (NORMAL / PNEUMONIA)
# ============================================================
# IMPORTANT:
# - Application de démonstration / aide à la décision.
# - Une prédiction IA ne constitue PAS un diagnostic médical.
# - En production: HTTPS, SSO/MFA, stockage chiffré, sauvegardes,
#   contrôle d'accès serveur, conformité réglementaire et audit.
# ============================================================

from __future__ import annotations

import os
import io
import sqlite3
import hashlib
import secrets
import hmac
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageEnhance, ImageOps

# --------------------------- CONFIGURATION ---------------------------
APP_DIR = Path(__file__).parent
ASSET_DIR = APP_DIR / "assets"
DB_PATH = APP_DIR / "radiologyai.db"
MODEL_CANDIDATES = [
    APP_DIR / "modele_vgg16.keras",
    APP_DIR / "artifacts" / "model.keras",
    APP_DIR / "artifacts" / "modele_vgg16.keras",
]
PROFILE_PATH = ASSET_DIR / "profil_medecin.webp"
HERO_PATH = ASSET_DIR / "hero_poumon.jpg"

st.set_page_config(
    page_title="RADIOLOGYAI | Plateforme de radiologie",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROLES = ["Administrateur", "Radiologue / Médecin", "Opérateur"]
STATUSES = ["À valider", "Validé", "À revoir", "Rejeté"]

# --------------------------- STYLE ---------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:linear-gradient(135deg,#f4f8ff 0%,#f8fbff 55%,#eef7ff 100%);}

/* CORRECTION GLOBALE DE L'EN-TETE STREAMLIT
   Supprime la barre supérieure qui crée un espace vide et évite
   que le premier titre soit masqué sous l'en-tête. */
header[data-testid="stHeader"] {
    height: 0 !important;
    min-height: 0 !important;
    background: transparent !important;
    visibility: hidden !important;
}
div[data-testid="stToolbar"] {
    visibility: hidden !important;
    height: 0 !important;
}
#MainMenu, footer {visibility: hidden !important;}
[data-testid="stAppViewBlockContainer"],
section.main > div.block-container,
.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2.5rem !important;
    margin-top: 0 !important;
}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#071b45 0%,#092c64 70%,#061b43 100%);}
[data-testid="stSidebar"] * {color:#f5f8ff !important;}
[data-testid="stSidebar"] .stButton button {
  background:rgba(255,255,255,.08); color:white; border:1px solid rgba(255,255,255,.13);
  border-radius:12px; text-align:left; font-weight:600; min-height:42px;
}
[data-testid="stSidebar"] .stButton button:hover {background:#0878f9;border-color:#0878f9;}
.block-container {padding-top:1.4rem !important;padding-bottom:2.5rem;max-width:1600px;}
h1,h2,h3 {color:#10234b !important; letter-spacing:-.5px;}
.hero {
  border-radius:24px; padding:26px 30px; color:#10234b;
  background:linear-gradient(105deg,#ffffff 0%,#eaf5ff 48%,#c8ecff 100%);
  border:1px solid #d4e7ff; box-shadow:0 12px 34px rgba(27,89,160,.10);
}
.hero h1 {font-size:clamp(26px,3vw,42px);line-height:1.08;margin:8px 0;color:#10234b !important;}
.hero p {font-size:16px;color:#385174;margin-bottom:0;}
.hero img {width:100%;height:220px;object-fit:cover;border-radius:18px;filter:brightness(1.13) contrast(1.04);}
.kpi {
  background:white;border:1px solid #dce9fa;border-radius:18px;padding:17px 18px;
  box-shadow:0 5px 18px rgba(23,73,132,.06);min-height:112px;
}
.kpi-label {font-size:13px;color:#5d6f8c;font-weight:600;}
.kpi-value {font-size:29px;color:#10234b;font-weight:800;margin-top:4px;}
.kpi-note {font-size:12px;color:#07845e;}
.panel {
  background:white;border:1px solid #dce9fa;border-radius:18px;padding:18px;
  box-shadow:0 5px 18px rgba(23,73,132,.05);
}
.role-card {border-radius:16px;padding:16px;background:#fff;border:1px solid #dce9fa;height:100%;}
.small-muted {color:#63738e;font-size:13px;}
div.stButton > button[kind="primary"] {background:#0868e8;border-color:#0868e8;border-radius:11px;font-weight:700;}
.stTabs [data-baseweb="tab-list"] {gap:8px;}
.stTabs [data-baseweb="tab"] {background:#eaf2ff;border-radius:10px 10px 0 0;padding:10px 16px;}
div[data-testid="stMetric"] {background:white;border:1px solid #dce9fa;padding:12px;border-radius:14px;}
hr {border-color:#dce7f5;}
</style>
""", unsafe_allow_html=True)

# --------------------------- DATABASE ---------------------------
def db():
    # timeout + busy_timeout réduisent les erreurs "database is locked".
    con = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout = 30000")
    con.execute("PRAGMA foreign_keys = ON")
    return con

def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 240_000)
    return salt.hex() + ":" + digest.hex()

def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, digest_hex = stored.split(":")
        candidate = hash_password(password, bytes.fromhex(salt_hex)).split(":")[1]
        return hmac.compare_digest(candidate, digest_hex)
    except Exception:
        return False

def init_db():
    """Crée les tables et ajoute les comptes initiaux sans doublons.

    INSERT OR IGNORE respecte la contrainte UNIQUE sur users.username.
    La fonction peut donc être rappelée à chaque redémarrage Streamlit.
    """
    with db() as con:
        con.execute("PRAGMA journal_mode = WAL")

        con.execute("""CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        )""")

        con.execute("""CREATE TABLE IF NOT EXISTS exams(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_code TEXT NOT NULL,
            patient_age INTEGER,
            patient_sex TEXT,
            image_name TEXT,
            image_blob BLOB,
            ai_result TEXT,
            probability REAL,
            status TEXT NOT NULL,
            doctor_comment TEXT,
            corrected_result TEXT,
            created_by INTEGER NOT NULL,
            validated_by INTEGER,
            created_at TEXT NOT NULL,
            validated_at TEXT
        )""")

        con.execute("""CREATE TABLE IF NOT EXISTS audit(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            action TEXT NOT NULL,
            details TEXT,
            created_at TEXT NOT NULL
        )""")

        seed_users = [
            ("admin", "Administrateur RADIOLOGYAI", "Administrateur", "Admin@2026"),
            ("medecin", "Dr. Radiologue Démonstration", "Radiologue / Médecin", "Medecin@2026"),
            ("operateur", "Opérateur Démonstration", "Opérateur", "Operateur@2026"),
        ]

        now = datetime.now().isoformat(timespec="seconds")
        for username, fullname, role, password in seed_users:
            con.execute(
                """INSERT OR IGNORE INTO users
                   (username, full_name, role, password_hash, active, created_at)
                   VALUES (?, ?, ?, ?, 1, ?)""",
                (username, fullname, role, hash_password(password), now),
            )

def audit(action: str, details: str = ""):
    user = st.session_state.get("user", {})
    with db() as con:
        con.execute("INSERT INTO audit(username,action,details,created_at) VALUES(?,?,?,?)",
                    (user.get("username", "system"), action, details, datetime.now().isoformat(timespec="seconds")))

def get_user(username: str):
    with db() as con:
        return con.execute("SELECT * FROM users WHERE username=? AND active=1", (username,)).fetchone()

def all_users():
    with db() as con:
        return pd.read_sql_query("SELECT id,username,full_name,role,active,created_at FROM users ORDER BY id DESC", con)

def get_exams(where="", params=()):
    with db() as con:
        return con.execute(f"SELECT * FROM exams {where} ORDER BY id DESC", params).fetchall()

def current_role():
    return st.session_state.user["role"]

def can_medical_records():
    # Les dossiers médicaux nominatifs sont réservés au médecin habilité.
    return current_role() == "Radiologue / Médecin"

def can_validate():
    return current_role() == "Radiologue / Médecin"

def is_admin():
    return current_role() == "Administrateur"

init_db()

# --------------------------- AUTHENTICATION ---------------------------
def login_screen():
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown("<div class='hero'>", unsafe_allow_html=True)
        st.markdown("### 🫁 RADIOLOGYAI")
        st.markdown("<h1>L’intelligence au service du diagnostic radiologique</h1>", unsafe_allow_html=True)
        st.markdown("<p>Analyse assistée • Validation médicale • Suivi sécurisé des examens</p>", unsafe_allow_html=True)
        if HERO_PATH.exists():
            st.image(str(HERO_PATH), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown("## Connexion à votre espace")
        st.caption("Connectez-vous avec votre compte professionnel.")
        with st.form("login_form"):
            username = st.text_input("Nom d'utilisateur", placeholder="Ex. medecin")
            password = st.text_input("Mot de passe", type="password")
            submit = st.form_submit_button("Se connecter", type="primary", use_container_width=True)
        if submit:
            user = get_user(username.strip())
            if user and verify_password(password, user["password_hash"]):
                st.session_state.user = dict(user)
                audit("Connexion", "Ouverture de session")
                st.rerun()
            st.error("Identifiants incorrects ou compte désactivé.")
        st.info("Comptes de démonstration disponibles après la première installation :")
        st.code("admin / Admin@2026\nmedecin / Medecin@2026\noperateur / Operateur@2026")
        st.warning("Changez immédiatement ces mots de passe avant toute utilisation réelle.")

if "user" not in st.session_state:
    login_screen()
    st.stop()

USER = st.session_state.user
ROLE = USER["role"]

# --------------------------- HELPERS ---------------------------
def metric_card(label, value, note, icon):
    st.markdown(f"""<div class="kpi">
      <div class="kpi-label">{icon} &nbsp; {label}</div>
      <div class="kpi-value">{value}</div>
      <div class="kpi-note">{note}</div></div>""", unsafe_allow_html=True)

def image_from_blob(blob):
    if not blob:
        return None
    try:
        return Image.open(io.BytesIO(blob)).convert("RGB")
    except Exception:
        return None

@st.cache_resource(show_spinner="Chargement du modèle VGG16...")
def load_model(path_string):
    import tensorflow as tf
    return tf.keras.models.load_model(path_string, compile=False)

def find_model():
    for p in MODEL_CANDIDATES:
        if p.exists():
            return p
    return None

def predict_xray(pil_image):
    model_path = find_model()
    if model_path is None:
        return None, None, "Modèle introuvable. Ajoutez modele_vgg16.keras à la racine ou artifacts/model.keras."
    try:
        import tensorflow as tf
        from tensorflow.keras.applications.vgg16 import preprocess_input
        model = load_model(str(model_path))
        img = ImageOps.fit(pil_image.convert("RGB"), (224, 224))
        arr = np.asarray(img, dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)
        arr = preprocess_input(arr)
        pred = np.asarray(model.predict(arr, verbose=0)).reshape(-1)
        # Le notebook utilise une sortie sigmoid: 0=NORMAL, 1=PNEUMONIA.
        probability = float(pred[0])
        label = "PNEUMONIA" if probability >= 0.5 else "NORMAL"
        confidence = probability if label == "PNEUMONIA" else 1.0 - probability
        return label, confidence, None
    except Exception as exc:
        return None, None, f"Erreur lors de l'analyse du modèle : {exc}"

def create_exam(patient_code, age, sex, filename, blob, result, probability):
    with db() as con:
        con.execute("""INSERT INTO exams(patient_code,patient_age,patient_sex,image_name,image_blob,
            ai_result,probability,status,created_by,created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (patient_code, age, sex, filename, blob, result, probability, "À valider",
             USER["id"], datetime.now().isoformat(timespec="seconds")))
    audit("Nouvelle analyse", f"Patient {patient_code} - {result}")

def status_badge(status):
    colors = {"À valider":"#fff1d6","Validé":"#d9fbe9","À revoir":"#fff3c4","Rejeté":"#ffe0e0"}
    return f"<span style='background:{colors.get(status,'#edf2f7')};padding:5px 10px;border-radius:20px;font-weight:700;font-size:12px'>{status}</span>"

def exam_dataframe(rows):
    data = []
    for r in rows:
        data.append({
            "ID": f"RA-{r['id']:04d}", "Patient": r["patient_code"],
            "Résultat IA": r["ai_result"] or "Non disponible",
            "Confiance": f"{(r['probability'] or 0)*100:.1f}%",
            "Statut": r["status"], "Créé le": r["created_at"][:16].replace("T"," ")
        })
    return pd.DataFrame(data)

# --------------------------- SIDEBAR ---------------------------
with st.sidebar:
    st.markdown("## 🫁 RADIOLOGYAI")
    if PROFILE_PATH.exists():
        st.image(str(PROFILE_PATH), width=82)
    st.markdown(f"**{USER['full_name']}**")
    st.caption(f"Rôle : {ROLE}")
    st.divider()

    pages = ["Accueil", "Analyse patient", "Validation médicale", "Galerie", "Performance"]
    if can_medical_records():
        pages += ["Dossiers & rapports", "Historique médical"]
    if is_admin():
        pages += ["Utilisateurs", "Journal d'audit", "Paramètres"]

    page = st.radio("NAVIGATION", pages, label_visibility="collapsed")
    st.divider()
    st.markdown("🔐 **Accès sécurisé**")
    st.caption("Les permissions sont appliquées selon votre rôle.")
    if st.button("Déconnexion", use_container_width=True):
        audit("Déconnexion", "Fermeture de session")
        del st.session_state["user"]
        st.rerun()

# --------------------------- TOP HEADER ---------------------------
c1, c2 = st.columns([4, 1])
with c1:
    st.markdown("### Hôpital régional de Thiès · Service de Radiologie")
with c2:
    st.markdown(f"<div style='text-align:right;color:#087b55;font-weight:700'>● Système actif</div>", unsafe_allow_html=True)

# --------------------------- PAGES ---------------------------
if page == "Accueil":
    a, b = st.columns([1.5, 1], gap="large")
    with a:
        st.markdown("""<div class="hero">
        <div style="font-weight:800;color:#078b82">✦ IA MÉDICALE · AIDE AU DIAGNOSTIC</div>
        <h1>L’intelligence au service du diagnostic radiologique</h1>
        <p>Analyse assistée des radiographies thoraciques, validation médicale et suivi des patients dans un espace sécurisé.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("＋  Démarrer une nouvelle analyse", type="primary"):
            st.session_state["quick_page"] = "Analyse patient"
            st.rerun()
    with b:
        if HERO_PATH.exists():
            st.image(str(HERO_PATH), use_container_width=True)
        else:
            st.info("Ajoutez une image hero dans assets/hero_poumon.jpg")

    rows = get_exams("WHERE created_by=?", (USER["id"],)) if ROLE == "Opérateur" else get_exams()
    total = len(rows)
    pending = sum(r["status"] == "À valider" for r in rows)
    validated = sum(r["status"] == "Validé" for r in rows)
    reviewed = sum(r["status"] in ("À revoir","Rejeté") for r in rows)
    avg_conf = np.mean([r["probability"] for r in rows if r["probability"] is not None]) if rows else 0
    st.markdown("#### Vue d'ensemble")
    cols = st.columns(4)
    with cols[0]: metric_card("Analyses réalisées", total, "Examens enregistrés", "🩻")
    with cols[1]: metric_card("En attente", pending, "À valider par un médecin", "📋")
    with cols[2]: metric_card("Validations", validated, "Examens validés", "🛡️")
    with cols[3]: metric_card("Confiance moyenne", f"{avg_conf*100:.1f}%", "Confiance IA indicative", "🎯")
    st.markdown("#### Activité récente")
    if rows:
        st.dataframe(exam_dataframe(rows[:8]), use_container_width=True, hide_index=True)
    else:
        st.info("Aucune analyse pour le moment. Commencez par importer une radiographie.")
    st.markdown("#### Rôles et permissions")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown("<div class='role-card'><h4>👑 Administrateur</h4><p>Gestion de la plateforme, des comptes, des rôles et du journal d'audit.</p></div>", unsafe_allow_html=True)
    with r2:
        st.markdown("<div class='role-card'><h4>🩺 Radiologue / Médecin</h4><p>Validation, correction, dossiers médicaux, historique et rapports.</p></div>", unsafe_allow_html=True)
    with r3:
        st.markdown("<div class='role-card'><h4>👤 Opérateur</h4><p>Création d'analyses et consultation de ses résultats autorisés.</p></div>", unsafe_allow_html=True)

elif page == "Analyse patient":
    st.title("🩻 Analyse d'un patient")
    st.caption("Importez une radiographie thoracique. Le modèle VGG16 doit être présent dans le projet.")
    with st.form("new_exam_form"):
        c1, c2, c3 = st.columns(3)
        with c1: patient_code = st.text_input("Code patient *", placeholder="Ex. PAT-0001")
        with c2: age = st.number_input("Âge", min_value=0, max_value=120, value=30)
        with c3: sex = st.selectbox("Sexe", ["Non renseigné","Femme","Homme"])
        uploaded = st.file_uploader("Radiographie thoracique", type=["png","jpg","jpeg"])
        submit = st.form_submit_button("Lancer l'analyse IA", type="primary", use_container_width=True)
    if submit:
        if not patient_code.strip() or uploaded is None:
            st.error("Veuillez renseigner le code patient et importer une image.")
        else:
            pil = Image.open(uploaded).convert("RGB")
            with st.spinner("Analyse de la radiographie en cours..."):
                label, confidence, error = predict_xray(pil)
            if error:
                st.error(error)
                st.info("Placez votre modèle entraîné dans le dossier du projet. L'application ne simulera pas de prédiction.")
            else:
                buffer = io.BytesIO()
                pil.save(buffer, format="JPEG", quality=92)
                create_exam(patient_code.strip(), int(age), sex, uploaded.name, buffer.getvalue(), label, confidence)
                st.session_state["last_exam_result"] = (label, confidence, pil)
                st.success("Analyse terminée et enregistrée. Elle attend une validation médicale.")
    if "last_exam_result" in st.session_state:
        label, confidence, pil = st.session_state["last_exam_result"]
        x, y = st.columns([1,1])
        with x: st.image(pil, caption="Radiographie analysée", use_container_width=True)
        with y:
            if label == "PNEUMONIA":
                st.error("Résultat IA : PNEUMONIA")
            else:
                st.success("Résultat IA : NORMAL")
            st.metric("Confiance du modèle", f"{confidence*100:.1f}%")
            st.warning("Résultat algorithmique à interpréter et confirmer par un médecin. Ne pas utiliser seul pour une décision clinique.")

elif page == "Validation médicale":
    if not can_validate():
        st.error("Accès réservé au rôle Radiologue / Médecin.")
        st.stop()
    st.title("🛡️ Validation médicale")
    st.caption("Le médecin examine le résultat IA et consigne sa décision.")
    rows = get_exams("WHERE status='À valider'")
    if not rows:
        st.success("Aucune analyse en attente.")
    for r in rows:
        with st.expander(f"RA-{r['id']:04d} · {r['patient_code']} · {r['ai_result']} · {r['created_at'][:16]}"):
            col1, col2 = st.columns([1,1.2])
            with col1:
                im = image_from_blob(r["image_blob"])
                if im: st.image(im, use_container_width=True)
            with col2:
                st.write(f"**Résultat IA :** {r['ai_result']}")
                st.write(f"**Confiance IA :** {(r['probability'] or 0)*100:.1f}%")
                corrected = st.selectbox("Conclusion médicale", ["NORMAL","PNEUMONIA","Indéterminé"], key=f"corr_{r['id']}")
                comment = st.text_area("Commentaire du médecin", key=f"comment_{r['id']}")
                action = st.radio("Décision", ["Valider","À revoir","Rejeter"], horizontal=True, key=f"action_{r['id']}")
                if st.button("Enregistrer la décision", key=f"save_{r['id']}", type="primary"):
                    status = {"Valider":"Validé","À revoir":"À revoir","Rejeter":"Rejeté"}[action]
                    with db() as con:
                        con.execute("""UPDATE exams SET status=?,doctor_comment=?,corrected_result=?,
                            validated_by=?,validated_at=? WHERE id=?""",
                            (status, comment, corrected, USER["id"], datetime.now().isoformat(timespec="seconds"), r["id"]))
                    audit("Validation médicale", f"RA-{r['id']} : {status} / {corrected}")
                    st.success("Décision médicale enregistrée.")
                    st.rerun()

elif page == "Galerie":
    st.title("🖼️ Galerie des radiographies")
    if ROLE == "Opérateur":
        rows = get_exams("WHERE created_by=?", (USER["id"],))
    elif ROLE == "Radiologue / Médecin":
        rows = get_exams()
    else:
        rows = []
    if not rows:
        st.info("Aucune image enregistrée.")
    else:
        search = st.text_input("Rechercher par code patient")
        filtered = [r for r in rows if search.lower() in r["patient_code"].lower()]
        for r in filtered:
            with st.expander(f"{r['patient_code']} · {r['ai_result']} · {r['status']}"):
                im = image_from_blob(r["image_blob"])
                if im: st.image(im, width=480)
                st.write(f"Statut : {r['status']} | Créé le : {r['created_at'][:16]}")

elif page == "Performance":
    st.title("📊 Performance de la plateforme")
    rows = get_exams("WHERE created_by=?", (USER["id"],)) if ROLE == "Opérateur" else get_exams()
    if rows:
        df = pd.DataFrame([dict(r) for r in rows])
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Répartition des résultats IA")
            st.bar_chart(df["ai_result"].fillna("Inconnu").value_counts())
        with c2:
            st.subheader("Statut des examens")
            st.bar_chart(df["status"].value_counts())
        st.metric("Nombre total d'examens", len(df))
        st.caption("Ces statistiques décrivent l'activité enregistrée, pas la performance clinique du modèle.")
    else:
        st.info("Les graphiques apparaîtront après les premières analyses.")

elif page == "Dossiers & rapports":
    if not can_medical_records():
        st.error("Accès réservé aux médecins habilités et administrateurs.")
        st.stop()
    st.title("📁 Dossiers médicaux & rapports")
    rows = get_exams()
    if rows:
        df = exam_dataframe(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        selected = st.selectbox("Choisir un examen", [r["id"] for r in rows],
                                format_func=lambda x: f"RA-{x:04d} · {next(r['patient_code'] for r in rows if r['id']==x)}")
        r = next(r for r in rows if r["id"] == selected)
        st.markdown("#### Détail du dossier")
        col1, col2 = st.columns(2)
        with col1:
            im = image_from_blob(r["image_blob"])
            if im: st.image(im, use_container_width=True)
        with col2:
            st.write(f"**Patient :** {r['patient_code']}")
            st.write(f"**Résultat IA :** {r['ai_result']}")
            st.write(f"**Conclusion médicale :** {r['corrected_result'] or 'Non renseignée'}")
            st.write(f"**Statut :** {r['status']}")
            st.write(f"**Commentaire :** {r['doctor_comment'] or 'Aucun'}")
            report = f"""RAPPORT RADIOLOGYAI
Examen : RA-{r['id']:04d}
Patient : {r['patient_code']}
Date : {r['created_at']}
Résultat IA : {r['ai_result']}
Confiance IA : {(r['probability'] or 0)*100:.1f}%
Conclusion médicale : {r['corrected_result'] or 'Non renseignée'}
Statut : {r['status']}
Commentaire : {r['doctor_comment'] or 'Aucun'}
Note : document de démonstration, à vérifier et signer par un professionnel habilité.
"""
            st.download_button("Télécharger le rapport TXT", report, file_name=f"rapport_RA_{r['id']}.txt")
    else:
        st.info("Aucun dossier disponible.")

elif page == "Historique médical":
    if not can_medical_records():
        st.error("Accès réservé aux médecins habilités et administrateurs.")
        st.stop()
    st.title("🕘 Historique médical")
    rows = get_exams()
    if rows:
        st.dataframe(exam_dataframe(rows), use_container_width=True, hide_index=True)
    else:
        st.info("Aucun historique disponible.")

elif page == "Utilisateurs":
    if not is_admin():
        st.error("Accès réservé à l'administrateur.")
        st.stop()
    st.title("👥 Gestion des utilisateurs")
    st.subheader("Créer un compte")
    with st.form("create_user"):
        c1,c2 = st.columns(2)
        with c1:
            new_username = st.text_input("Identifiant")
            full_name = st.text_input("Nom complet")
        with c2:
            new_role = st.selectbox("Rôle", ROLES)
            new_password = st.text_input("Mot de passe temporaire", type="password")
        create = st.form_submit_button("Créer l'utilisateur", type="primary")
    if create:
        if not new_username.strip() or not full_name.strip() or len(new_password) < 10:
            st.error("Renseignez tous les champs. Le mot de passe doit contenir au moins 10 caractères.")
        else:
            try:
                with db() as con:
                    con.execute("INSERT INTO users(username,full_name,role,password_hash,active,created_at) VALUES(?,?,?,?,1,?)",
                        (new_username.strip(),full_name.strip(),new_role,hash_password(new_password),datetime.now().isoformat(timespec="seconds")))
                audit("Création utilisateur", f"{new_username} / {new_role}")
                st.success("Compte créé.")
                st.rerun()
            except sqlite3.IntegrityError:
                st.error("Cet identifiant existe déjà.")
    st.subheader("Comptes existants")
    users = all_users()
    st.dataframe(users, use_container_width=True, hide_index=True)
    st.caption("Pour désactiver ou réactiver un compte, sélectionnez son identifiant ci-dessous.")
    if not users.empty:
        uid = st.selectbox("Utilisateur", users["id"].tolist())
        selected_user = users[users["id"] == uid].iloc[0]
        new_active = st.toggle("Compte actif", value=bool(selected_user["active"]), key=f"active_{uid}")
        if st.button("Enregistrer le statut"):
            with db() as con:
                con.execute("UPDATE users SET active=? WHERE id=?", (int(new_active), int(uid)))
            audit("Modification utilisateur", f"ID {uid} actif={new_active}")
            st.success("Statut mis à jour.")
            st.rerun()

elif page == "Journal d'audit":
    if not is_admin():
        st.error("Accès réservé à l'administrateur.")
        st.stop()
    st.title("🧾 Journal d'audit")
    with db() as con:
        logs = pd.read_sql_query("SELECT username,action,details,created_at FROM audit ORDER BY id DESC LIMIT 500", con)
    st.dataframe(logs, use_container_width=True, hide_index=True)

elif page == "Paramètres":
    if not is_admin():
        st.error("Accès réservé à l'administrateur.")
        st.stop()
    st.title("⚙️ Paramètres de la plateforme")
    st.write("**Base de données :** SQLite locale")
    model_path = find_model()
    st.write(f"**Modèle IA :** {model_path.name if model_path else 'Non installé'}")
    st.write("**Architecture attendue :** VGG16, entrée 224×224×3, sortie sigmoid binaire.")
    st.warning("Avant déploiement hospitalier, remplacez SQLite local par une base sécurisée, activez HTTPS/MFA et configurez les sauvegardes.")

# --------------------------- FOOTER ---------------------------
st.divider()
st.caption("RADIOLOGYAI · Aide à la décision radiologique · Une sortie IA ne remplace jamais l'interprétation et la validation d'un professionnel de santé.")
