import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
from preparation import CAT, CLASSES, NUM

PLATEFORMES = {"Instagram": "Instagram", "TikTok": "TikTok", "Les deux": "Both"}
SORTIES = {"Peu": "low", "Moyennement": "medium", "Beaucoup": "high"}


@st.cache_resource
def charger_modele():
    return joblib.load(RACINE / "models/modele.joblib")


st.set_page_config(page_title="Es-tu accro aux réseaux sociaux ?", layout="centered")
st.markdown("""<style>
.block-container {max-width: 720px; padding-top: 3rem}
h1 {font-size: 1.9rem !important; font-weight: 700}
.petit {color: #6b6b6b !important; font-size: .9rem !important; margin-bottom: .2rem !important}
.niveau {font-size: 2.6rem !important; font-weight: 700 !important; line-height: 1.1 !important; margin: 0 0 1rem !important}
.echelle {display: flex; gap: 6px}
.echelle div {flex: 1; padding-top: 8px; border-top: 6px solid #e4e4e1; color: #9a9a9a; font-size: .85rem}
.echelle div.on {border-color: #1f1f1f; color: #1f1f1f; font-weight: 600}
</style>""", unsafe_allow_html=True)

st.title("Es-tu accro aux réseaux sociaux ?")

a, b, c = st.columns(3)
reseaux = a.number_input("Réseaux sociaux (h/jour)", 1.0, 8.0, 4.5, 0.5, format="%.1f")
ecran = b.number_input("Écran avant de dormir (h)", 0.5, 3.0, 1.5, 0.5, format="%.1f")
sommeil = c.number_input("Sommeil (h/nuit)", 4.0, 9.0, 6.5, 0.5, format="%.1f")

a, b, c = st.columns(3)
sport = a.number_input("Sport (h/jour)", 0.0, 2.0, 1.0, 0.5, format="%.1f")
plateforme = b.selectbox("Plateforme", PLATEFORMES)
sorties = c.selectbox("Tu vois tes amis en vrai", SORTIES, index=1)

profils = pd.DataFrame([{
    "age": 16,
    "daily_social_media_hours": reseaux,
    "sleep_hours": sommeil,
    "screen_time_before_sleep": ecran,
    "CGPA": 3.0,
    "physical_activity": sport,
    "gender": genre,
    "platform_usage": PLATEFORMES[plateforme],
    "social_interaction_level": SORTIES[sorties],
} for genre in ("female", "male")])[NUM + CAT]

modele = charger_modele()
probas = pd.DataFrame(modele.predict_proba(profils), columns=modele.classes_).mean()
niveau = probas.idxmax()

st.divider()
st.markdown('<p class="petit">Ton niveau</p>', unsafe_allow_html=True)
st.markdown(f'<p class="niveau">{niveau.capitalize()}</p>', unsafe_allow_html=True)
cases = "".join(f'<div class="{"on" if c == niveau else ""}">{c.capitalize()}</div>' for c in CLASSES)
st.markdown(f'<div class="echelle">{cases}</div>', unsafe_allow_html=True)
