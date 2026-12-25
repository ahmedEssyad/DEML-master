import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
MODELE = RACINE / "models/modele.joblib"
sys.path.insert(0, str(RACINE / "src"))
from preparation import CAT, CLASSES, NUM

GENRES = {"Femme": "female", "Homme": "male"}
PLATEFORMES = {"Instagram": "Instagram", "TikTok": "TikTok", "Les deux": "Both"}
INTERACTIONS = {"Faible": "low", "Moyen": "medium", "Élevé": "high"}


@st.cache_resource
def charger_modele():
    return joblib.load(MODELE)


st.set_page_config(page_title="Addiction aux réseaux sociaux")
st.title("Addiction aux réseaux sociaux")
st.write("Renseignez les habitudes d'un étudiant pour estimer son niveau d'addiction.")
st.info("Projet pédagogique (groupe 13). Le score d'addiction du jeu de données semble calculé "
        "par une formule : le résultat n'est pas un diagnostic médical.")

if not MODELE.exists():
    st.error("Modèle introuvable. Lancez d'abord `python src/entrainer.py` depuis la racine du projet.")
    st.stop()

with st.form("profil"):
    gauche, droite = st.columns(2)
    with gauche:
        age = st.slider("Âge (ans)", 13, 19, 16)
        genre = st.selectbox("Genre", GENRES)
        cgpa = st.slider("Moyenne générale (CGPA, de 2 à 4)", 2.0, 4.0, 3.0, 0.1,
                         help="Moyenne générale, de 2 à 4 dans les données. Nous supposons une échelle "
                              "américaine sur 4. Ce n'est pas une note sur 20.")
        activite = st.slider("Activité physique (heures par jour)", 0.0, 2.0, 1.0, 0.1)
        interaction = st.selectbox("Interactions sociales réelles (hors ligne)", INTERACTIONS, index=1)
    with droite:
        plateforme = st.selectbox("Plateforme utilisée", PLATEFORMES)
        reseaux = st.slider("Réseaux sociaux (heures par jour)", 1.0, 8.0, 4.5, 0.1)
        ecran = st.slider("Écran avant de dormir (heures)", 0.5, 3.0, 1.7, 0.1)
        sommeil = st.slider("Sommeil (heures par nuit)", 4.0, 9.0, 6.5, 0.1)
    valider = st.form_submit_button("Estimer le niveau", type="primary")

if valider:
    profil = pd.DataFrame([{
        "age": age,
        "daily_social_media_hours": reseaux,
        "sleep_hours": sommeil,
        "screen_time_before_sleep": ecran,
        "CGPA": cgpa,
        "physical_activity": activite,
        "gender": GENRES[genre],
        "platform_usage": PLATEFORMES[plateforme],
        "social_interaction_level": INTERACTIONS[interaction],
    }])[NUM + CAT]
    modele = charger_modele()
    probas = dict(zip(modele.classes_, modele.predict_proba(profil)[0]))

    st.subheader(f"Niveau estimé : {modele.predict(profil)[0]}")
    for classe in CLASSES:
        st.progress(float(probas[classe]), text=f"{classe.capitalize()} : {probas[classe]:.0%}")
    st.caption("Probabilités estimées par le modèle. Aucune donnée n'est enregistrée.")
