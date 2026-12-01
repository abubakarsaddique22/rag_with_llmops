
import mlflow
import json
from pathlib import Path
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


# Local MLflow SQLite tracking
mlflow.set_tracking_uri("sqlite:///mlflow.db")


# Set paths for the JSON file
ROOT_DIR = Path(__file__).parent.parent
JSON_FILE_PATH = ROOT_DIR / "historical_runs.json"


# Champion / challenger promotion tag scheme.
STAGE_TAG = "stage"
CHAMPION = "champion"
CHALLENGER = "challenger"
ARCHIVED = "archived"


def log_run_info(run_id: str, run_name: str):
    if JSON_FILE_PATH.exists():
        with open(JSON_FILE_PATH, "r", encoding="utf-8") as file:
            historical_runs = json.load(file)
    else:
        historical_runs = []

    run_dict = {
        "run_id": run_id,
        "run_name": run_name
    }

    historical_runs.append(run_dict)

    with open(JSON_FILE_PATH, "w", encoding="utf-8") as file:
        json.dump(historical_runs, file, indent=4)


def get_metrics_from_runs(tag_name: str, experiment_id: str):
    searched_runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.phase = '{tag_name}'",
        output_format="list"
    )

    all_metrics = []

    for run in searched_runs:
        metrics_dict = run.data.metrics
        all_metrics.append(metrics_dict)

    return all_metrics


def get_metrics_from_stage(stage_name: str, experiment_id: str):
    return get_run_by_stage(stage_name, experiment_id).data.metrics


def get_run_info(run_id: str):
    run = mlflow.get_run(run_id)
    return run.data.metrics


def find_runs_by_stage(stage_name: str, experiment_id: str) -> list:
    """Find all runs carrying a particular stage tag."""
    return mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.{STAGE_TAG} = '{stage_name}'",
        output_format="list"
    )


def get_run_by_stage(stage_name: str, experiment_id: str):
    """Find exactly one run with the requested stage tag."""
    runs = find_runs_by_stage(stage_name, experiment_id)

    if len(runs) != 1:
        raise RuntimeError(
            f"Expected exactly 1 run tagged {STAGE_TAG}={stage_name!r}, "
            f"found {len(runs)}. "
            "Fix the tags in the MLflow UI."
        )

    return runs[0]


def set_stage(run_id: str, stage_name: str) -> None:
    """Set or overwrite the stage tag."""
    MlflowClient().set_tag(run_id, STAGE_TAG, stage_name)


def clear_stage(run_id: str) -> None:
    """Remove the stage tag."""
    try:
        MlflowClient().delete_tag(run_id, STAGE_TAG)
    except MlflowException:
        pass


def demote_stale_challengers(experiment_id: str) -> int:
    """Clear leftover challenger tags."""
    stale = find_runs_by_stage(CHALLENGER, experiment_id)

    for run in stale:
        clear_stage(run.info.run_id)

    return len(stale)


def promote_challenger(experiment_id: str) -> tuple[str, str]:
    """Promote challenger and archive current champion."""
    champion = get_run_by_stage(CHAMPION, experiment_id)
    challenger = get_run_by_stage(CHALLENGER, experiment_id)

    set_stage(champion.info.run_id, ARCHIVED)
    set_stage(challenger.info.run_id, CHAMPION)

    remaining = find_runs_by_stage(CHAMPION, experiment_id)

    if len(remaining) != 1:
        raise RuntimeError(
            f"Post-promotion invariant broken: "
            f"{len(remaining)} champion runs found."
        )

    return champion.info.run_id, challenger.info.run_id


def reject_challenger(experiment_id: str) -> str:
    """Reject challenger without changing champion."""
    challenger = get_run_by_stage(CHALLENGER, experiment_id)
    clear_stage(challenger.info.run_id)

    return challenger.info.run_id


if __name__ == "__main__":

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    experiment = mlflow.get_experiment_by_name("rag-app")

    if experiment is None:
        raise RuntimeError("Experiment 'rag-app' does not exist.")

    experiment_id = experiment.experiment_id

    print(f"MLflow Tracking URI: {mlflow.get_tracking_uri()}")
    print(f"Experiment ID: {experiment_id}")
