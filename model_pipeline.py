"""Pipeline ML modulaire (Churn) : préparation, entraînement, évaluation, sauvegarde."""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TARGET = "Exited"
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """Charge le CSV, prétraite les données et les sépare en train/test.

    Étapes (identiques au notebook) : encodage de Gender, suppression des
    colonnes inutiles, séparation features / cible, train_test_split.

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test.
        random_state (int): graine aléatoire du split.

    Returns:
        tuple: x_train, x_test, y_train, y_test
    """
    df = pd.read_csv(csv_path)
    if TARGET not in df.columns:
        raise ValueError(f"Colonne cible '{TARGET}' absente du fichier.")

    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
    df = df.drop(columns=[c for c in COLUMNS_TO_DROP if c in df.columns])

    x = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier et retourne le modèle."""
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    rf.fit(x_train, y_train)
    return rf


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle, affiche les métriques et retourne l'accuracy."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy score : {accuracy * 100:.2f}%")
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    print("Rapport de classification :")
    print(classification_report(y_test, y_pred))
    return accuracy


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    model = joblib.load(path)
    print(f"Modèle chargé : {path}")
    return model


FEATURE_COLUMNS = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
GENDER_MAP = {"Female": 0, "Male": 1}  # ordre alphabétique de LabelEncoder


def predict(model, features: dict) -> int:
    """Prédit le churn (0 = reste, 1 = part) pour un client.

    Applique le même prétraitement que prepare_data() : encodage de Gender
    (LabelEncoder : Female=0, Male=1) et mêmes colonnes dans le même ordre.
    Geography est ignorée (supprimée à l'entraînement).
    """
    df = pd.DataFrame([features])
    if df["Gender"].iloc[0] not in GENDER_MAP:
        raise ValueError("Gender doit être 'Male' ou 'Female'.")
    df["Gender"] = df["Gender"].map(GENDER_MAP)
    df = df[FEATURE_COLUMNS]
    return int(model.predict(df)[0])
