from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RACINE = Path(__file__).resolve().parents[1]
DONNEES = RACINE / "data/raw/Social_Media_Addiction.csv"
GRAINE = 42
CIBLE = "addiction_level"
CLASSES = ["faible", "modéré", "élevé"]
NUM = ["age", "daily_social_media_hours", "sleep_hours",
       "screen_time_before_sleep", "CGPA", "physical_activity"]
CAT = ["gender", "platform_usage", "social_interaction_level"]
NOUVELLES = ["ratio_ecran_sommeil", "deficit_sommeil", "deux_plateformes"]


def charger():
    d = pd.read_csv(DONNEES).dropna(how="all")
    d["platform_usage"] = d["platform_usage"].replace("Insta", "Instagram")
    return d.drop_duplicates().reset_index(drop=True)


def niveaux(score, bas=4, haut=7):
    return pd.cut(score, [-np.inf, bas, haut, np.inf], labels=CLASSES).astype(str)


def ajouter_variables(X):
    X = X.copy()
    X["ratio_ecran_sommeil"] = X["daily_social_media_hours"] / X["sleep_hours"]
    X["deficit_sommeil"] = (8 - X["sleep_hours"]).clip(lower=0)
    X["deux_plateformes"] = (X["platform_usage"] == "Both").astype(int)
    return X


def creer_pipeline(modele):
    num = Pipeline([("imputation", SimpleImputer(strategy="median")), ("echelle", StandardScaler())])
    cat = Pipeline([("imputation", SimpleImputer(strategy="most_frequent")),
                    ("encodage", OneHotEncoder(handle_unknown="ignore"))])
    return Pipeline([
        ("variables", FunctionTransformer(ajouter_variables)),
        ("preparation", ColumnTransformer([("num", num, NUM + NOUVELLES), ("cat", cat, CAT)])),
        ("modele", modele)])
