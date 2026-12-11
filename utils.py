import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sb
from pathlib import Path


# Chemins
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "datas" / "diamonds.csv"

# Ordre des catégories
CUT_ORDER = [
    "Fair",
    "Good",
    "Very Good",
    "Premium",
    "Ideal"
]

COLOR_ORDER = [
    "J", "I", "H", "G", "F", "E", "D"
]

CLARITY_ORDER = [
    "I1", "SI2", "SI1", "VS2",
    "VS1", "VVS2", "VVS1", "IF"
]

# Seuils
MIN_CARAT = 0
MIN_PRICE = 0

def verifier_qualite(df):
    """
    Retourne un résumé de la qualité des données.
    """
    return pd.DataFrame({
        "valeurs_manquantes": df.isna().sum(),
        "pourcentage_manquant": df.isna().mean() * 100,
        "doublons": [df.duplicated().sum()] * len(df.columns)
    })

def supprimer_doublons(df):
    return df.drop_duplicates().copy()

def detecter_dimensions_invalides(df):
    dimensions = [
        col for col in ["x", "y", "z", "length_mm"]
        if col in df.columns
    ]

    return df[dimensions].le(0).any(axis=1)

def supprimer_dimensions_invalides(df):
    df = df.copy()

    mask = detecter_dimensions_invalides(df)

    return df.loc[~mask].copy()

def calculer_prix_carat(df):
    df = df.copy()

    df["price_per_carat"] = np.where(
        df["carat"] > 0,
        df["price"] / df["carat"],
        np.nan
    )

    return df

def filtrer_donnees(df, filtres=None, intervalles=None):

    resultat = df.copy()

    # Filtrage par catégories ou valeurs exactes
    if filtres:
        for colonne, valeur in filtres.items():

            if isinstance(valeur, (list, tuple, set)):
                resultat = resultat[
                    resultat[colonne].isin(valeur)
                ]
            else:
                resultat = resultat[
                    resultat[colonne] == valeur
                ]

    # Filtrage par intervalles numériques
    if intervalles:
        for colonne, (minimum, maximum) in intervalles.items():

            resultat = resultat[
                resultat[colonne].between(minimum, maximum)
            ]

    return resultat

def detecter_valeurs_aberrantes(df, colonne):

    q1 = df[colonne].quantile(0.25)
    q3 = df[colonne].quantile(0.75)

    iqr = q3 - q1

    borne_inf = q1 - 1.5 * iqr
    borne_sup = q3 + 1.5 * iqr

    mask = (
        (df[colonne] < borne_inf) |
        (df[colonne] > borne_sup)
    )

    return df.loc[mask].copy()

class DatasetExplorer:

    def __init__(self, path=DATA_PATH):

        self.path = path
        self.df = None

    # 1. Charger le dataset
    def charger_donnees(self, path=None):

        chemin = path if path is not None else self.path

        self.df = pd.read_csv(chemin)

        return self.df

    # 2. Afficher les informations générales
    def informations(self):

        if self.df is None:
            raise ValueError("Veuillez charger un dataset.")

        return self.df.info()

    # 3. Statistiques descriptives
    def statistiques(self):

        if self.df is None:
            raise ValueError("Veuillez charger un dataset.")

        return self.df.describe(include="all")

    # 4. Vérifier les valeurs manquantes
    def verifier_valeurs_manquantes(self):

        if self.df is None:
            raise ValueError("Veuillez charger un dataset.")

        return self.df.isna().sum()

    # 5. Regroupement des données
    def grouper_donnees(self, colonnes, variable, methode="mean"):

        if self.df is None:
            raise ValueError("Veuillez charger un dataset.")

        return self.df.groupby(
            colonnes,
            observed=True
        )[variable].agg(methode)

    # 6. Nettoyage général
    def nettoyer_donnees(self):

        if self.df is None:
            raise ValueError("Veuillez charger un dataset.")

        self.df = supprimer_doublons(self.df)

        self.df = supprimer_dimensions_invalides(self.df)

        return self.df

    # 7. Calcul du prix au carat
    def ajouter_prix_carat(self):

        if self.df is None:
            raise ValueError("Veuillez charger un dataset.")

        self.df = calculer_prix_carat(self.df)

        return self.df

    # 8. Filtrer les données
    def filtrer(self, filtres=None, intervalles=None):

        if self.df is None:
            raise ValueError("Veuillez charger un dataset.")

        return filtrer_donnees(
            self.df,
            filtres=filtres,
            intervalles=intervalles
        )

    # 9. Préparer les données
    def preparer_donnees(self):

        self.nettoyer_donnees()
        self.ajouter_prix_carat()

        return self.df