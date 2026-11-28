"""Déploiement Prefect : planification quotidienne des flows.

Terminal 1 : prefect server start
Terminal 2 : prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
             python deploiement_prefect.py
Terminal 3 : prefect deployment ls
             prefect deployment run 'all/ml-pipeline-all'
"""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import (
    flow_all,
    flow_clean,
    flow_code,
    flow_evaluate,
    flow_install,
    flow_prepare,
    flow_train,
)

DAILY_2AM = CronSchedule(cron="0 2 * * *", timezone="Africa/Tunis")

if __name__ == "__main__":
    serve(
        # Pipeline complet : tous les jours à 02:00 (heure de Tunis)
        flow_all.to_deployment(
            name="ml-pipeline-all",
            schedules=[DAILY_2AM],
            tags=["mlops", "full-pipeline"],
        ),
        # Les autres flows restent déclenchables à la demande
        flow_install.to_deployment(name="ml-pipeline-install", tags=["mlops", "setup"]),
        flow_code.to_deployment(name="ml-pipeline-code", tags=["mlops", "code"]),
        flow_prepare.to_deployment(name="ml-pipeline-prepare", tags=["mlops"]),
        flow_train.to_deployment(name="ml-pipeline-train", tags=["mlops", "training"]),
        flow_evaluate.to_deployment(
            name="ml-pipeline-evaluate", tags=["mlops", "evaluation"]
        ),
        flow_clean.to_deployment(
            name="ml-pipeline-clean", tags=["mlops", "maintenance"]
        ),
    )
