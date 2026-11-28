"""Point d'entrée CLI du pipeline ML."""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn")
    parser.add_argument("--data", default="Churn_Modelling.csv", help="Fichier CSV")
    parser.add_argument("--model", default="classifier.joblib", help="Fichier modèle")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument("--train", action="store_true", help="Entraîner et sauvegarder")
    parser.add_argument(
        "--evaluate", action="store_true", help="Évaluer le modèle sauvegardé"
    )
    parser.add_argument("--all", action="store_true", help="Exécuter tout le pipeline")
    args = parser.parse_args()

    if not (args.prepare or args.train or args.evaluate or args.all):
        parser.print_help()
        return

    x_train, x_test, y_train, y_test = prepare_data(args.data)
    print(f"Données prêtes : train={x_train.shape}, test={x_test.shape}")

    if args.train or args.all:
        model = train_model(x_train, y_train)
        save_model(model, args.model)

    if args.evaluate or args.all:
        model = load_model(args.model)
        evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
