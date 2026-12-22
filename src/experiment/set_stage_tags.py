"""Champion / challenger `stage` tags code se lagane ka helper.

Pehla champion bootstrap karne ke liye, ya galat lage tags theek karne ke liye.
Project root se chalayein:

    uv run python src\\experiment\\set_stage_tags.py --list
    uv run python src\\experiment\\set_stage_tags.py --champion righteous-ram-201 --challenger adaptable-lynx-3

Ye sirf `stage` tag badalta hai. Runs, metrics aur artifacts ko nahi chhuta.
Jis stage ka naya run diya jaye, usi stage ka purana tag baqi runs se hata diya
jata hai, taake har stage par hamesha exactly 1 run rahe.
"""
import argparse
import sys
from pathlib import Path as _P

_ROOT = _P(__file__).resolve().parents[2]
sys.path[:0] = [str(_ROOT), str(_ROOT / "src")]

import dagshub
import mlflow
from mlflow import MlflowClient

from utils.mlflow_utils import (
    CHALLENGER,
    CHAMPION,
    STAGE_TAG,
    clear_stage,
    find_runs_by_stage,
    set_stage,
)

EXPERIMENT_NAME = "rag-app"


def print_runs(experiment_id: str) -> None:
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        order_by=["attributes.start_time DESC"],
        output_format="list",
    )
    print(f"\n{'run name':<28} {'run id':<34} {'status':<10} {'stage':<11} phase")
    print("-" * 95)
    for run in runs:
        stage = run.data.tags.get(STAGE_TAG, "-")
        phase = run.data.tags.get("phase", "-")
        print(f"{run.info.run_name:<28} {run.info.run_id:<34} {run.info.status:<10} {stage:<11} {phase}")
    print()


def resolve_run(experiment_id: str, run_name: str):
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"attributes.run_name = '{run_name}'",
        output_format="list",
    )
    if len(runs) != 1:
        raise SystemExit(
            f"Run name {run_name!r}: exactly 1 match chahiye, mile {len(runs)}. "
            "`--list` se naam check karein."
        )
    return runs[0]


def assign_stage(experiment_id: str, stage_name: str, run) -> None:
    # is stage par jo bhi doosre runs hain unka tag hata do
    for other in find_runs_by_stage(stage_name, experiment_id):
        if other.info.run_id != run.info.run_id:
            clear_stage(other.info.run_id)
            print(f"cleared stage={stage_name} from {other.info.run_name}")

    set_stage(run.info.run_id, stage_name)
    print(f"set stage={stage_name} on {run.info.run_name} ({run.info.run_id})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Set champion/challenger stage tags on MLflow runs.")
    parser.add_argument("--list", action="store_true", help="saare runs aur unke stage tags dikhao")
    parser.add_argument("--champion", help="run NAME jo champion banana ha")
    parser.add_argument("--challenger", help="run NAME jo challenger banana ha (optional)")
    parser.add_argument(
        "--drop-phase",
        nargs="+",
        metavar="RUN_NAME",
        help="in runs se `phase` tag hata do (noise threshold ke sample se bahar karne ke liye)",
    )
    args = parser.parse_args()

    if not (args.list or args.champion or args.challenger or args.drop_phase):
        parser.error("kam az kam ek option dein: --list, --champion, --challenger ya --drop-phase")

    dagshub.init(repo_owner="abubakarsaddique3434", repo_name="rag_with_llmops", mlflow=True)
    mlflow.set_tracking_uri("https://dagshub.com/abubakarsaddique3434/rag_with_llmops.mlflow")

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise SystemExit(f"Experiment {EXPERIMENT_NAME!r} nahi mila.")
    experiment_id = experiment.experiment_id

    if args.list:
        print_runs(experiment_id)

    for run_name in args.drop_phase or []:
        run = resolve_run(experiment_id, run_name)
        try:
            MlflowClient().delete_tag(run.info.run_id, "phase")
            print(f"removed phase tag from {run_name}")
        except mlflow.exceptions.MlflowException:
            print(f"{run_name}: phase tag tha hi nahi")

    if not (args.champion or args.challenger):
        if args.drop_phase:
            print_runs(experiment_id)
        return

    champion = resolve_run(experiment_id, args.champion) if args.champion else None
    challenger = resolve_run(experiment_id, args.challenger) if args.challenger else None

    if champion and challenger and champion.info.run_id == challenger.info.run_id:
        raise SystemExit("Ek hi run champion aur challenger dono nahi ho sakta.")

    if champion:
        assign_stage(experiment_id, CHAMPION, champion)
    if challenger:
        assign_stage(experiment_id, CHALLENGER, challenger)

    print_runs(experiment_id)


if __name__ == "__main__":
    main()
