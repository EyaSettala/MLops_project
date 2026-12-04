"""Pipeline Prefect du projet MLOps (Churn).

Chaque task appelle main.py (ou un outil de qualité) avec le Python du venv.
Lancement :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

VENV_DIR = Path("venv")
PYTHON_BIN = VENV_DIR / "bin" / "python"
MAIN_PY = Path("main.py")
MODEL_PIPELINE_PY = Path("model_pipeline.py")
PIPELINE_PY = Path("pipeline_prefect.py")
TEST_FILE = Path("tests") / "test_model_pipeline.py"
MODEL_PATH = Path("classifier.joblib")

# Les étapes qualité / sécurité ne ciblent que nos 3 fichiers
# (sinon le venv serait scanné : très long et hors sujet).
CODE_FILES = [str(MAIN_PY), str(MODEL_PIPELINE_PY), str(PIPELINE_PY)]


def _run(cmd, allow_failure=False):
    """Exécute une commande, journalise la sortie dans Prefect."""
    logger = get_run_logger()
    logger.info("$ %s", " ".join(cmd))
    result = subprocess.run(  # nosec B603 - commande construite par le code
        cmd, capture_output=True, text=True, check=False
    )
    if result.stdout:
        logger.info("\n%s", result.stdout)
    if result.stderr:
        logger.warning("\n%s", result.stderr)
    if result.returncode != 0 and not allow_failure:
        raise RuntimeError(f"Commande en échec (code {result.returncode}): {cmd}")
    return result


# --------------------------------------------------------------------------
# Étape 06 : récupération du projet depuis le repo Git remote
# --------------------------------------------------------------------------
@task(name="sync-repo")
def sync_repo() -> None:
    """Récupère la dernière version du projet (git pull)."""
    logger = get_run_logger()
    if not Path(".git").exists():
        logger.warning("Pas de dépôt Git ici : synchronisation ignorée.")
        return
    result = _run(["git", "pull", "--ff-only"], allow_failure=True)
    if result.returncode != 0:
        logger.warning("git pull a échoué (modifs locales ?) : on continue.")


# --------------------------------------------------------------------------
# Étape 1 : environnement et dépendances
# --------------------------------------------------------------------------
@task(name="create-venv")
def create_venv() -> None:
    """Crée le venv s'il n'existe pas."""
    logger = get_run_logger()
    if PYTHON_BIN.exists():
        logger.info("venv déjà présent.")
        return
    _run([sys.executable, "-m", "venv", str(VENV_DIR)])


@task(name="install-dependencies")
def install_dependencies() -> None:
    """Installe les dépendances de requirements.txt dans le venv."""
    _run([str(PYTHON_BIN), "-m", "pip", "install", "-r", "requirements.txt"])
    get_run_logger().info("Dépendances installées.")


# --------------------------------------------------------------------------
# Étape 4 : suivi du code (uniquement sur nos 3 fichiers)
# --------------------------------------------------------------------------
@task(name="format-code")
def format_code() -> None:
    """Formatage avec black."""
    _run([str(PYTHON_BIN), "-m", "black", *CODE_FILES])


@task(name="check-quality")
def check_quality() -> None:
    """Qualité du code avec flake8 (compatible black)."""
    _run(
        [
            str(PYTHON_BIN),
            "-m",
            "flake8",
            "--max-line-length=88",
            "--extend-ignore=E203,W503",
            *CODE_FILES,
        ]
    )


@task(name="check-security")
def check_security() -> None:
    """Sécurité avec bandit (sévérité moyenne et plus)."""
    _run([str(PYTHON_BIN), "-m", "bandit", "-ll", "-q", *CODE_FILES])


@task(name="run-unit-tests")
def run_unit_tests() -> None:
    """Exécute les tests unitaires avec pytest."""
    _run([str(PYTHON_BIN), "-m", "pytest", "-q", str(TEST_FILE)])


# --------------------------------------------------------------------------
# Étapes data / modèle : appels à main.py
# --------------------------------------------------------------------------
@task(name="prepare-data")
def prepare_data() -> None:
    """Préparation des données : main.py --prepare."""
    _run([str(PYTHON_BIN), str(MAIN_PY), "--prepare"])
    get_run_logger().info("Data preparation complete.")


@task(name="train-model")
def train_model() -> None:
    """Entraînement : main.py --train (entraîne puis sauvegarde le modèle)."""
    _run([str(PYTHON_BIN), str(MAIN_PY), "--train"])
    get_run_logger().info("Model training complete.")


@task(name="save-model")
def save_model() -> None:
    """Vérifie que main.py --train a bien sauvegardé le modèle."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle non sauvegardé : {MODEL_PATH}")
    size_kb = MODEL_PATH.stat().st_size / 1024
    get_run_logger().info("Modèle sauvegardé : %s (%.0f Ko)", MODEL_PATH, size_kb)


@task(name="load-model")
def load_model() -> None:
    """Charge le modèle sauvegardé via model_pipeline.load_model."""
    code = "from model_pipeline import load_model; " f"load_model('{MODEL_PATH}')"
    _run([str(PYTHON_BIN), "-c", code])


@task(name="evaluate-model")
def evaluate_model() -> None:
    """Évaluation : main.py --evaluate (charge le modèle puis évalue)."""
    _run([str(PYTHON_BIN), str(MAIN_PY), "--evaluate"])
    get_run_logger().info("Model evaluation complete.")


@task(name="clean-artifacts")
def clean_artifacts() -> None:
    """Supprime modèle, caches Python et pytest (le venv est conservé)."""
    MODEL_PATH.unlink(missing_ok=True)
    for pattern in ("__pycache__", ".pytest_cache"):
        for path in Path(".").glob(f"**/{pattern}"):
            if VENV_DIR not in path.parents:
                shutil.rmtree(path, ignore_errors=True)


@task(name="launch-api")
def launch_api() -> None:
    """Lance l'API FastAPI avec uvicorn (Ctrl+C pour l'arrêter)."""
    logger = get_run_logger()
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}. Lance d'abord --flow train."
        )
    logger.info("API disponible sur http://127.0.0.1:8000/docs")
    try:
        subprocess.run(  # nosec B603
            [
                str(PYTHON_BIN),
                "-m",
                "uvicorn",
                "app:app",
                "--host",
                "0.0.0.0",  # nosec B104
                "--port",
                "8000",
            ],
            check=False,
        )
    except KeyboardInterrupt:
        logger.info("API arrêtée par l'utilisateur.")


# --------------------------------------------------------------------------
# Flows
# --------------------------------------------------------------------------
@flow(name="install", log_prints=True)
def flow_install() -> None:
    sync_repo()
    create_venv()
    install_dependencies()


@flow(name="code", log_prints=True)
def flow_code() -> None:
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="prepare", log_prints=True)
def flow_prepare() -> None:
    prepare_data()


@flow(name="train", log_prints=True)
def flow_train() -> None:
    prepare_data()
    train_model()
    save_model()


@flow(name="evaluate", log_prints=True)
def flow_evaluate() -> None:
    load_model()
    evaluate_model()


@flow(name="clean", log_prints=True)
def flow_clean() -> None:
    clean_artifacts()


@flow(name="all", log_prints=True)
def flow_all() -> None:
    sync_repo()
    create_venv()
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()
    prepare_data()
    train_model()
    save_model()
    evaluate_model()


@flow(name="api", log_prints=True)
def flow_api() -> None:
    launch_api()


FLOWS = {
    "install": flow_install,
    "code": flow_code,
    "prepare": flow_prepare,
    "train": flow_train,
    "entrainement": flow_train,  # alias utilisé dans l'énoncé
    "evaluate": flow_evaluate,
    "api": flow_api,
    "clean": flow_clean,
    "all": flow_all,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline Prefect - Churn")
    parser.add_argument("--flow", choices=sorted(FLOWS), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()


if __name__ == "__main__":
    main()
