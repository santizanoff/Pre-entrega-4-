"""Pipeline trazable de IA: Orquestación con Prefect 3.0 + Observabilidad en MLflow.

Integra la ingesta asíncrona resiliente (Módulo 2), la orquestación modular en
Prefect 3.0 (Módulo 3) y el seguimiento completo de experimentos, artefactos y
Model Registry en MLflow (Módulo 4).

Variables de entorno relevantes (sin hardcoding de URIs en el código):
    - API_BASE_URL: URL base de la API fuente (por defecto JSONPlaceholder).
    - MLFLOW_TRACKING_URI: URI del Tracking Server de MLflow (ej. http://127.0.0.1:5000).
    - PREFECT_API_URL: URI opcional del servidor local de Prefect.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from dotenv import load_dotenv
from mlflow.models import infer_signature
from prefect import flow, task
from prefect.context import get_run_context
from prefect.logging import get_run_logger
from prefect.runtime import deployment as prefect_deployment_runtime
from prefect.runtime import flow_run as prefect_flow_run_runtime
from prefect.tasks import exponential_backoff
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Asegurar que la raíz del proyecto esté disponible en sys.path para reutilizar ingestion.client
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.client import DataCollector

DEFAULT_ENDPOINTS = ["/posts", "/todos"]
DEFAULT_EXPERIMENT_NAME = "AI_Automation_Pipeline"
DEFAULT_REGISTERED_MODEL = "AI_Automation_Resource_Classifier"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "mlops"


def _resolve_prefect_lineage() -> dict[str, str]:
    """Obtiene los identificadores de ejecución y despliegue de Prefect para linaje en MLflow."""
    flow_run_id = prefect_flow_run_runtime.id
    flow_run_name = prefect_flow_run_runtime.name
    deployment_id = prefect_deployment_runtime.id

    if not flow_run_id or not deployment_id:
        try:
            ctx = get_run_context()
            if getattr(ctx, "flow_run", None) is not None:
                flow_run_id = flow_run_id or str(ctx.flow_run.id)
                flow_run_name = flow_run_name or ctx.flow_run.name
                deployment_id = deployment_id or getattr(ctx.flow_run, "deployment_id", None)
        except Exception:
            pass

    return {
        "prefect_flow_run_id": str(flow_run_id or "unknown"),
        "prefect_flow_run_name": str(flow_run_name or "unknown"),
        "prefect_deployment_id": str(deployment_id or "manual-run"),
    }


def _configure_mlflow_tracking(experiment_name: str) -> str:
    """Configura el Tracking Server de MLflow desde variables de entorno y selecciona experimento.

    [Integración MLflow - Configuración]:
    Evita el hardcoding de URIs leyendo MLFLOW_TRACKING_URI desde el entorno (.env o sistema).
    Si no está definida, MLflow usa su almacén local por defecto sin fallar.
    """
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(experiment_name)
    return mlflow.get_tracking_uri()


@task(
    name="fetch-api-dataset",
    description="Ingesta asíncrona y resiliente desde API REST con reintentos exponenciales.",
    retries=3,
    retry_delay_seconds=exponential_backoff(backoff_factor=2),
    retry_jitter_factor=0.2,
    tags=["ingestion", "api"],
)
async def fetch_api_dataset(
    base_url: str,
    endpoints: list[str],
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Descarga colecciones de recursos desde la API reutilizando DataCollector."""
    logger = get_run_logger()
    logger.info("Inicio fetch_api_dataset: base_url=%s | endpoints=%s", base_url, endpoints)

    start_time = time.perf_counter()
    async with DataCollector(base_url=base_url, timeout=timeout) as collector:
        responses = await asyncio.gather(
            *[collector.get_data(endpoint, raise_on_transient=True) for endpoint in endpoints]
        )

    records: list[dict[str, Any]] = []
    for endpoint, payload in zip(endpoints, responses):
        resource_type = endpoint.strip("/").split("/")[0] or "unknown"
        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict):
                    records.append({"resource_type": resource_type, "endpoint": endpoint, "payload": item})
        elif isinstance(payload, dict):
            records.append({"resource_type": resource_type, "endpoint": endpoint, "payload": payload})
        else:
            logger.warning("Respuesta omitida en %s (sin contenido válido).", endpoint)

    if not records:
        raise RuntimeError("No se obtuvieron registros válidos desde la API.")

    elapsed = time.perf_counter() - start_time
    logger.info("Fin fetch_api_dataset: %s registros descargados en %.3fs.", len(records), elapsed)
    return records


@task(
    name="prepare-features",
    description="Limpia, normaliza y persiste el dataset tabular con trazabilidad temporal.",
    tags=["transformation", "features"],
)
def prepare_features(
    raw_records: list[dict[str, Any]],
    output_dir: str = "data/processed/mlops",
) -> tuple[pd.DataFrame, str]:
    """Transforma los JSON crudos en un DataFrame limpio y guarda el CSV resultante."""
    logger = get_run_logger()
    logger.info("Inicio prepare_features: procesando %s registros crudos.", len(raw_records))

    ingested_at = datetime.now(timezone.utc).isoformat()
    cleaned_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, Any]] = set()

    for entry in raw_records:
        resource_type = entry["resource_type"]
        payload = entry["payload"]
        resource_id = payload.get("id")
        title = " ".join(str(payload.get("title", "")).split())
        if not title or resource_id is None:
            continue

        dedup_key = (resource_type, resource_id)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        cleaned_rows.append(
            {
                "resource_type": resource_type,
                "resource_id": resource_id,
                "user_id": payload.get("userId"),
                "title": title,
                "title_length": len(title),
                "word_count": len(title.split()),
                "endpoint": entry["endpoint"],
                "ingested_at_utc": ingested_at,
            }
        )

    df = pd.DataFrame(cleaned_rows)
    if df.empty or df["resource_type"].nunique() < 2:
        raise ValueError("Se requieren al menos dos clases válidas en el dataset para entrenar el modelo.")

    base_path = Path(output_dir)
    if not base_path.is_absolute():
        base_path = PROJECT_ROOT / base_path

    now = datetime.now(timezone.utc)
    run_folder = base_path / now.strftime("%Y-%m-%d")
    run_folder.mkdir(parents=True, exist_ok=True)

    dataset_path = run_folder / f"dataset_{now.strftime('%Y-%m-%d_%H%M%S')}.csv"
    df.to_csv(dataset_path, index=False, encoding="utf-8")

    rel_dataset_path = str(dataset_path.relative_to(PROJECT_ROOT))
    logger.info(
        "Fin prepare_features: %s registros limpios | distribución=%s | archivo=%s",
        len(df),
        df["resource_type"].value_counts().to_dict(),
        rel_dataset_path,
    )
    return df, str(dataset_path)


@task(
    name="train-and-evaluate-model",
    description="Entrena un clasificador scikit-learn y genera reportes de evaluación.",
    tags=["training", "evaluation"],
)
def train_and_evaluate_model(
    df: pd.DataFrame,
    test_size: float,
    random_state: int,
    max_features: int,
    regularization_c: float,
    max_iter: int,
    output_dir: str = "data/processed/mlops",
) -> dict[str, Any]:
    """Entrena un Pipeline TF-IDF + LogisticRegression y genera artefactos de evaluación."""
    logger = get_run_logger()
    logger.info("Inicio train_and_evaluate_model: filas=%s | test_size=%s", len(df), test_size)

    X = df["title"]
    y = df["resource_type"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))),
            (
                "classifier",
                LogisticRegression(
                    C=regularization_c,
                    max_iter=max_iter,
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_weighted": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "train_samples": float(len(X_train)),
        "test_samples": float(len(X_test)),
    }

    base_path = Path(output_dir)
    if not base_path.is_absolute():
        base_path = PROJECT_ROOT / base_path

    now = datetime.now(timezone.utc)
    run_folder = base_path / now.strftime("%Y-%m-%d")
    run_folder.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y-%m-%d_%H%M%S")

    # Reporte CSV de evaluación para auditar métricas y predicciones de prueba
    eval_csv_path = run_folder / f"evaluation_report_{stamp}.csv"
    eval_df = pd.DataFrame(
        {
            "title": X_test.values,
            "actual_label": y_test.values,
            "predicted_label": y_pred,
            "is_correct": (y_test.values == y_pred),
        }
    )
    eval_df.to_csv(eval_csv_path, index=False, encoding="utf-8")

    # Gráfico PNG de matriz de confusión como artefacto visual en MLflow
    chart_png_path = run_folder / f"confusion_matrix_{stamp}.png"
    labels = sorted(y.unique().tolist())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Matriz de Confusión (Accuracy={metrics['accuracy']:.3f})")
    fig.tight_layout()
    fig.savefig(chart_png_path, dpi=150)
    plt.close(fig)

    input_example = pd.DataFrame({"title": X_test.iloc[:3].tolist()})
    signature = infer_signature(X_test.iloc[:3], y_pred[:3])

    logger.info(
        "Fin train_and_evaluate_model: accuracy=%.4f | f1_weighted=%.4f",
        metrics["accuracy"],
        metrics["f1_weighted"],
    )
    return {
        "model": model,
        "metrics": metrics,
        "eval_csv_path": str(eval_csv_path),
        "chart_png_path": str(chart_png_path),
        "input_example": input_example,
        "signature": signature,
    }


@flow(
    name="ai-automation-traceable-pipeline",
    description="Pipeline de IA end-to-end orquestado en Prefect 3.0 con trazabilidad completa en MLflow.",
    log_prints=True,
)
async def traceable_ai_pipeline(
    base_url: str | None = None,
    endpoints: list[str] | None = None,
    output_dir: str = "data/processed/mlops",
    timeout: float = 10.0,
    test_size: float = 0.2,
    random_state: int = 42,
    max_features: int = 500,
    regularization_c: float = 1.0,
    max_iter: int = 300,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    registered_model_name: str = DEFAULT_REGISTERED_MODEL,
) -> dict[str, str]:
    """Ejecuta el pipeline completo envolviendo todas las tareas bajo un único run de MLflow."""
    load_dotenv(PROJECT_ROOT / ".env")
    logger = get_run_logger()

    resolved_base_url = base_url or os.getenv("API_BASE_URL", "https://jsonplaceholder.typicode.com")
    resolved_endpoints = endpoints if endpoints is not None else DEFAULT_ENDPOINTS

    # [Integración MLflow - 1] Configurar URI desde entorno y fijar experimento AI_Automation_Pipeline
    active_tracking_uri = _configure_mlflow_tracking(experiment_name)
    lineage = _resolve_prefect_lineage()

    logger.info(
        "Iniciando pipeline trazable | Prefect flow_run_id=%s | MLflow URI=%s | Experimento=%s",
        lineage["prefect_flow_run_id"],
        active_tracking_uri,
        experiment_name,
    )

    # [Integración MLflow - 2] Abrir un único Run en el @flow (evita runs huérfanos por @task)
    run_name = f"prefect-{lineage['prefect_flow_run_name']}"
    with mlflow.start_run(run_name=run_name) as mlflow_run:
        # [Integración MLflow - 3] Registrar hiperparámetros e inputs del Flow
        mlflow.log_params(
            {
                "api_base_url": resolved_base_url,
                "endpoints": ",".join(resolved_endpoints),
                "timeout": timeout,
                "output_dir": output_dir,
                "test_size": test_size,
                "random_state": random_state,
                "tfidf_max_features": max_features,
                "logreg_c": regularization_c,
                "logreg_max_iter": max_iter,
                "registered_model_name": registered_model_name,
            }
        )

        # [Integración MLflow - 4] Vincular Prefect <-> MLflow mediante tags de linaje
        mlflow.set_tags(
            {
                "prefect_flow_run_id": lineage["prefect_flow_run_id"],
                "prefect_flow_run_name": lineage["prefect_flow_run_name"],
                "prefect_deployment_id": lineage["prefect_deployment_id"],
                "prefect_flow_name": "ai-automation-traceable-pipeline",
                "orchestrator": "prefect-3.0",
                "source_domain": "api-text-classification",
            }
        )

        # Ejecución de tareas atómicas orquestadas por Prefect
        raw_records = await fetch_api_dataset(
            base_url=resolved_base_url,
            endpoints=resolved_endpoints,
            timeout=timeout,
        )
        dataset_df, dataset_csv_path = prepare_features(
            raw_records=raw_records,
            output_dir=output_dir,
        )
        training_output = train_and_evaluate_model(
            df=dataset_df,
            test_size=test_size,
            random_state=random_state,
            max_features=max_features,
            regularization_c=regularization_c,
            max_iter=max_iter,
            output_dir=output_dir,
        )

        # [Integración MLflow - 5] Registrar métricas cuantitativas de evaluación
        mlflow.log_metrics(training_output["metrics"])
        mlflow.log_metric("dataset_total_rows", float(len(dataset_df)))

        # [Integración MLflow - 6] Subir artefactos persistentes (dataset, reporte CSV y gráfico PNG)
        mlflow.log_artifact(dataset_csv_path, artifact_path="datasets")
        mlflow.log_artifact(training_output["eval_csv_path"], artifact_path="evaluation")
        mlflow.log_artifact(training_output["chart_png_path"], artifact_path="evaluation")

        # [Integración MLflow - 7] Registrar modelo en el MLflow Model Registry con firma y ejemplo
        model_info = mlflow.sklearn.log_model(
            sk_model=training_output["model"],
            name="resource_classifier_model",
            registered_model_name=registered_model_name,
            signature=training_output["signature"],
            input_example=training_output["input_example"],
        )

        mlflow_run_id = mlflow_run.info.run_id
        mlflow.set_tag("mlflow_model_uri", model_info.model_uri)

        logger.info(
            "Trazabilidad completada | prefect_flow_run_id=%s | mlflow_run_id=%s | model_uri=%s",
            lineage["prefect_flow_run_id"],
            mlflow_run_id,
            model_info.model_uri,
        )

        return {
            "prefect_flow_run_id": lineage["prefect_flow_run_id"],
            "prefect_deployment_id": lineage["prefect_deployment_id"],
            "mlflow_run_id": mlflow_run_id,
            "mlflow_experiment_id": mlflow_run.info.experiment_id,
            "model_uri": model_info.model_uri,
            "registered_model_name": registered_model_name,
            "evaluation_report": training_output["eval_csv_path"],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ejecuta el pipeline trazable Prefect 3.0 + MLflow."
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Proporción de validación (default: 0.2).")
    parser.add_argument("--random-state", type=int, default=42, help="Semilla aleatoria (default: 42).")
    parser.add_argument("--max-features", type=int, default=500, help="Vocabulario máximo TF-IDF (default: 500).")
    parser.add_argument("--c", type=float, default=1.0, help="Regularización C de LogisticRegression (default: 1.0).")
    parser.add_argument("--max-iter", type=int, default=300, help="Iteraciones máximas (default: 300).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = asyncio.run(
        traceable_ai_pipeline(
            test_size=args.test_size,
            random_state=args.random_state,
            max_features=args.max_features,
            regularization_c=args.c,
            max_iter=args.max_iter,
        )
    )
    print("\n=== Resumen de Trazabilidad Prefect <-> MLflow ===")
    for key, value in summary.items():
        print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
