import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
from preparation import CAT, CLASSES, NUM

GENRES = {"Femme": "female", "Homme": "male"}
PLATEFORMES = {"Instagram": "Instagram", "TikTok": "TikTok", "Les deux": "Both"}
SORTIES = {"Peu": "low", "Moyennement": "medium", "Beaucoup": "high"}


@st.cache_resource
def charger_modele():
    return joblib.load(RACINE / "models/modele.joblib")


st.set_page_config(page_title="Addiction aux réseaux sociaux", layout="centered")
st.markdown("""<style>
.block-container {max-width: 760px; padding-top: 3rem}
h1 {font-size: 1.9rem !important; font-weight: 700}
.niveau {font-size: 2.6rem !important; font-weight: 700 !important; line-height: 1.1 !important; margin: 0 0 .4rem !important}
.petit {color: #6b6b6b !important; font-size: .9rem !important; margin-bottom: .2rem !important}
[data-testid="stMetricValue"] {font-size: 1.3rem !important}
</style>""", unsafe_allow_html=True)

st.title("Addiction aux réseaux sociaux")
st.markdown('<p class="petit">Projet de machine learning, groupe 13</p>', unsafe_allow_html=True)

a, b, c = st.columns(3)
age = a.number_input("Âge", 13, 19, 16)
genre = b.selectbox("Genre", GENRES)
plateforme = c.selectbox("Plateforme", PLATEFORMES)

a, b, c = st.columns(3)
reseaux = a.number_input("Réseaux sociaux (h/jour)", 1.0, 8.0, 4.5, 0.5, format="%.1f")
ecran = b.number_input("Écran avant de dormir (h)", 0.5, 3.0, 1.5, 0.5, format="%.1f")
sommeil = c.number_input("Sommeil (h/nuit)", 4.0, 9.0, 6.5, 0.5, format="%.1f")

a, b, c = st.columns(3)
sport = a.number_input("Sport (h/jour)", 0.0, 2.0, 1.0, 0.5, format="%.1f")
moyenne = b.number_input("Moyenne (sur 4)", 2.0, 4.0, 3.0, 0.1, format="%.1f")
sorties = c.selectbox("Vie sociale hors ligne", SORTIES, index=1)

profil = pd.DataFrame([{
    "age": age,
    "daily_social_media_hours": reseaux,
    "sleep_hours": sommeil,
    "screen_time_before_sleep": ecran,
    "CGPA": moyenne,
    "physical_activity": sport,
    "gender": GENRES[genre],
    "platform_usage": PLATEFORMES[plateforme],
    "social_interaction_level": SORTIES[sorties],
}])[NUM + CAT]

modele = charger_modele()
probas = dict(zip(modele.classes_, modele.predict_proba(profil)[0]))
niveau = modele.predict(profil)[0]

st.divider()
st.markdown('<p class="petit">Niveau prédit</p>', unsafe_allow_html=True)
st.markdown(f'<p class="niveau">{niveau.capitalize()}</p>', unsafe_allow_html=True)
cols = st.columns(3)
for col, c in zip(cols, CLASSES):
    col.metric(c.capitalize(), f"{probas[c]:.0%}")
