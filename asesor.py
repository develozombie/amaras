"""Inference and recommendation; no network calls or customer database access."""

from __future__ import annotations

import csv
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from analisis import CAT, INPUTS, LOG, RATIOS, ROOT

CONCERN_COLLECTIONS = {
    "frizz": ["Bendito Clima de Lima", "Diosa Rulosa", "Largo Amazónico"],
    "hidratacion": ["Amor de Verano", "Diosa Rulosa", "Magia Andina"],
    "definicion_rizos": ["Diosa Rulosa"],
    "grasa_raices": ["Raíces y Puntas Felices"],
    "dano": ["Reparación Divina", "Magia Andina"],
    "quiebre_largo": ["Largo Amazónico", "Reparación Divina"],
}
_LOCK = threading.Lock()


class Asesor:
    def __init__(self) -> None:
        self.model = mlflow.pyfunc.load_model(str(ROOT / "modelo"))
        self.pipeline = mlflow.sklearn.load_model(str(ROOT / "modelo"))
        self.config = json.loads((ROOT / "config_app.json").read_text())
        self.catalog = pd.read_csv(ROOT / "artefactos" / "catalogo.csv")
        self.segments = self.config["segmentos"]

    def validate(self, data: dict) -> pd.DataFrame:
        if not isinstance(data, dict) or set(data) != set(INPUTS):
            raise ValueError(f"Se requieren exactamente estas variables: {', '.join(INPUTS)}")
        checked = {}
        for field in LOG + RATIOS:
            if isinstance(data[field], bool) or not isinstance(data[field], (int, float)):
                raise ValueError(f"{field}: se requiere un número.")
            value = float(data[field])
            if not np.isfinite(value):
                raise ValueError(f"{field}: se requiere un número finito.")
            bounds = self.config["numericos"][field]
            if not bounds["min"] <= value <= bounds["max"]:
                raise ValueError(f"{field}: fuera del rango validado [{bounds['min']}, {bounds['max']}]. Derivar a revisión.")
            if field in {"frecuencia_compras", "sesiones", "recencia_dias"} and value % 1:
                raise ValueError(f"{field}: debe ser entero.")
            checked[field] = int(value) if field in {"recencia_dias", "frecuencia_compras"} else value
        for field in CAT:
            value = str(data[field]) if field == "coloracion" else data[field]
            if value not in self.config["categoricos"][field]:
                raise ValueError(f"{field}: categoría no validada.")
            checked[field] = value
        if checked["mix_shampoo"] + checked["mix_tratamiento"] > 1.001:
            raise ValueError("Los mixes de categorías no pueden sumar más de 1.")
        if checked["sesiones"] == 0 and (checked["tasa_carrito"] or checked["tasa_abandono"]):
            raise ValueError("Sin sesiones no puede haber tasas de carrito o abandono.")
        return pd.DataFrame([checked], columns=INPUTS)

    def routine(self, concern: str, hair: str, segment: int | None = None) -> list[str]:
        if concern not in CONCERN_COLLECTIONS:
            raise ValueError("Preocupación capilar fuera del dominio.")
        preferred = CONCERN_COLLECTIONS[concern]
        catalog = self.catalog.copy()
        catalog["score"] = catalog.coleccion.map(
            {name: 10 - rank * 2 for rank, name in enumerate(preferred)}
        ).fillna(0)
        if hair in {"rizado", "crespo"}:
            catalog.loc[catalog.coleccion.eq("Diosa Rulosa"), "score"] += 2
        selected = []
        # A routine is constrained to complementary product roles, not four
        # sizes of the same shampoo. Same rules apply to all ages and zones.
        for types in [
            {"Shampoo"}, {"Acondicionador"}, {"Mascarilla", "Tratamiento"},
            {"Crema para peinar", "Sérum", "Spray", "Óleo", "Pre-shampoo"},
        ]:
            pool = catalog[catalog.tipo_producto.isin(types)].sort_values(["score", "precio_lista", "sku"], ascending=[False, True, True])
            if pool.empty:
                raise ValueError("Catálogo insuficiente para construir una rutina.")
            selected.append(str(pool.iloc[0].sku))
        return selected

    def template(self, skus: list[str], concern: str, channel: str, segment: int | None) -> dict:
        products = self.catalog.set_index("sku").loc[skus]
        message = f"Tu rutina para {concern.replace('_', ' ')}: limpieza, acondicionamiento y cuidado complementario. Revisa las indicaciones del envase y elige según tu necesidad. ¿La exploramos?"
        return {"segmento": segment, "skus": skus, "mensaje": message[:300] if channel == "WhatsApp" else message}

    def predict(self, data: dict, channel: str = "WhatsApp", log: bool = True) -> dict:
        start = time.perf_counter()
        if channel not in {"WhatsApp", "E-commerce"}:
            raise ValueError("Canal no soportado.")
        frame = self.validate(data)
        segment = int(self.model.predict(frame)[0])
        estimator = self.pipeline.named_steps["modelo"]
        z = self.pipeline.named_steps["preparacion"].transform(frame)
        if hasattr(estimator, "predict_proba"):
            probability = np.sort(estimator.predict_proba(z)[0])
            margin = float(probability[-1] - probability[-2])
        else:
            distance = np.sort(estimator.transform(z)[0])
            margin = float((distance[1] - distance[0]) / max(distance[1], 1e-9))
        skus = self.routine(frame.iloc[0].preocupacion_principal, frame.iloc[0].tipo_cabello, segment)
        need = frame.iloc[0].preocupacion_principal.replace("_", " ")
        result = {
            "segmento": segment, "nombre": self.segments[str(segment)]["nombre"],
            "accion": f"Revisar necesidad de {need} y ofrecer una rutina complementaria; no prometer efectos médicos.",
            "margen_asignacion": round(margin, 4),
            "revision_asignacion": margin < 0.10,
            "rutina": self.catalog.set_index("sku").loc[skus].reset_index()[["sku", "nombre_producto", "coleccion", "tipo_producto", "precio_lista"]].to_dict("records"),
            "borrador": self.template(skus, frame.iloc[0].preocupacion_principal, channel, segment)["mensaje"],
            "publicacion": "BLOQUEADA: requiere revisión de catálogo/claims y consentimiento para contacto saliente.",
            "version_modelo": self.config["version_modelo"],
            "modo_redaccion": "plantilla determinista; no se ha invocado un LLM en esta consulta",
        }
        if log:
            log_inference(result, time.perf_counter() - start, "ok")
        return result


def log_inference(result: dict, seconds: float, status: str) -> None:
    path = Path(os.environ.get("AMARAS_INFERENCIAS_PATH", ROOT / "evidencia" / "inferencias.csv"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        exists = path.exists() and path.stat().st_size > 0
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["request_id", "fecha_utc", "version_modelo", "segmento", "latencia_ms", "estado"])
            if not exists:
                writer.writeheader()
            writer.writerow({
                "request_id": str(uuid.uuid4()), "fecha_utc": datetime.now(timezone.utc).isoformat(),
                "version_modelo": result.get("version_modelo", "sin_version"),
                "segmento": result.get("segmento"), "latencia_ms": round(seconds*1000, 3), "estado": status,
            })


def evaluate_recommender() -> dict:
    from sklearn.metrics.pairwise import cosine_similarity
    from analisis import CUTOFF, OUT, load_data, save_json

    tables = load_data()
    o, d = tables["ordenes"], tables["detalle_transacciones"]
    past = o[o.fecha_compra <= CUTOFF]
    future = o[(o.fecha_compra > CUTOFF) & (o.fecha_compra <= pd.Timestamp("2025-12-31"))]
    past_lines = d.merge(past[["id_transaccion", "id_consumidora"]], on="id_transaccion")
    future_lines = d.merge(future[["id_transaccion", "id_consumidora"]], on="id_transaccion")
    matrix = pd.crosstab(past_lines.id_consumidora, past_lines.sku).clip(upper=1)
    similarity = cosine_similarity(matrix.T)
    np.fill_diagonal(similarity, 0)
    popularity = matrix.sum().sort_values(ascending=False).index.tolist()[:4]
    future_items = future_lines.groupby("id_consumidora").sku.agg(set)
    records = []
    for customer, expected in future_items.items():
        scores = matrix.loc[customer].to_numpy() @ similarity
        personalized = matrix.columns[np.argsort(-scores)[:4]].tolist()
        for name, predicted in [("popularidad", popularity), ("colaborativo_item_coseno", personalized)]:
            hits = len(set(predicted) & expected)
            records.append({
                "modelo": name, "recall_at_4": hits/len(expected),
                "precision_at_4": hits/4, "acierto_at_4": int(hits > 0),
            })
    summary = pd.DataFrame(records).groupby("modelo").mean().reset_index()
    summary.to_csv(OUT / "comparacion_recomendadores.csv", index=False)
    result = {
        "n_evaluadas": len(future_items), "metricas": summary.to_dict("records"),
        "despliegue": "Rutina por contenido y roles, no colaborativo. La similitud solo se evalúa offline: popularidad o afinidad no prueban pertinencia cosmética.",
        "reglas": "Ninguna asociación entre colecciones supera canastas>=20 y lift>1.05. No se inventan reglas.",
    }
    save_json(OUT / "recomendacion.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate_recommender(), ensure_ascii=False, indent=2))
