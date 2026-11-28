"""Reproducible, CSV-only CRISP-DM analysis for Group 3."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "Datos_Amaras" / "csv"
OUT = ROOT / "resultados"
SEED = 986
CUTOFF = pd.Timestamp("2025-09-30")
LOG = ["recencia_dias", "frecuencia_compras", "ticket_promedio", "sesiones"]
RATIOS = [
    "participacion_digital", "tasa_carrito", "tasa_abandono",
    "descuento_medio", "mix_tratamiento", "mix_shampoo",
]
CAT = ["tipo_cabello", "nivel_dano", "coloracion", "preocupacion_principal"]
INPUTS = LOG + RATIOS + CAT
DIGITAL = {"ecommerce", "marketplace", "social_commerce", "whatsapp"}
TABLES = ["consumidoras", "productos", "ordenes", "detalle_transacciones", "interacciones", "campanas"]


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_data(folder: Path = DATA) -> dict[str, pd.DataFrame]:
    tables = {name: pd.read_csv(folder / f"{name}.csv", encoding="utf-8-sig") for name in TABLES}
    for table, field in [
        ("ordenes", "fecha_compra"), ("interacciones", "fecha_sesion"),
        ("productos", "fecha_lanzamiento"), ("campanas", "fecha_inicio"), ("campanas", "fecha_fin"),
    ]:
        tables[table][field] = pd.to_datetime(tables[table][field], errors="raise")
    return tables


def audit(tables: dict[str, pd.DataFrame]) -> dict:
    c, p, o, d, s, campaigns = (tables[k] for k in TABLES)
    checks = {}
    for table, key in [
        ("consumidoras", "id_consumidora"), ("productos", "sku"),
        ("ordenes", "id_transaccion"), ("detalle_transacciones", "id_linea"),
        ("interacciones", "id_sesion"), ("campanas", "id_campana"),
    ]:
        checks[f"{table}_pk"] = bool(tables[table][key].notna().all() and tables[table][key].is_unique)
    checks["pedidos_consumidoras_fk"] = bool(o.id_consumidora.isin(c.id_consumidora).all())
    checks["lineas_pedidos_fk"] = bool(d.id_transaccion.isin(o.id_transaccion).all())
    checks["lineas_productos_fk"] = bool(d.sku.isin(p.sku).all())
    checks["sesiones_consumidoras_fk"] = bool(s.id_consumidora.isin(c.id_consumidora).all())
    checks["cantidades_precios_positivos"] = bool((d[["cantidad", "precio_pagado", "monto_linea"]] > 0).all().all())
    checks["cantidades_enteras"] = bool((d.cantidad % 1 == 0).all())
    checks["descuento_rango"] = bool(d.descuento_pct.between(0, 1).all())
    checks["importe_linea"] = bool(np.isclose(d.cantidad * d.precio_pagado, d.monto_linea, atol=0.005).all())
    sums = d.groupby("id_transaccion").monto_linea.sum()
    checks["importe_pedido"] = bool(np.isclose(o.set_index("id_transaccion").monto_total, sums.reindex(o.id_transaccion), atol=0.005).all())
    checks["lineas_pedido"] = bool((o.set_index("id_transaccion").n_lineas == d.groupby("id_transaccion").size().reindex(o.id_transaccion)).all())
    price = d.merge(p[["sku", "precio_lista"]], on="sku", validate="many_to_one")
    checks["precio_con_descuento"] = bool(np.isclose(price.precio_pagado, (price.precio_lista * (1 - price.descuento_pct)).round(2), atol=0.011).all())
    checks["booleanos_funnel"] = bool(s[["agrego_carrito", "abandono_carrito", "compra_en_sesion"]].isin([0, 1]).all().all())
    checks["abandono_requiere_carrito"] = bool((s.abandono_carrito <= s.agrego_carrito).all())
    checks["compras_requieren_carrito"] = bool((s.compra_en_sesion <= s.agrego_carrito).all())
    checks["abandono_no_compra"] = not bool(((s.abandono_carrito == 1) & (s.compra_en_sesion == 1)).any())
    purchased = s[s.compra_en_sesion == 1].merge(
        o, on="id_transaccion", suffixes=("_sesion", "_pedido"), how="left", validate="one_to_one"
    )
    checks["sesion_pedido_consistente"] = bool(
        purchased.id_consumidora_pedido.notna().all()
        and (purchased.id_consumidora_sesion == purchased.id_consumidora_pedido).all()
        and (purchased.fecha_sesion == purchased.fecha_compra).all()
        and purchased.canal.isin(DIGITAL).all()
    )
    checks["pedidos_digitales_con_sesion"] = set(o.loc[o.canal.isin(DIGITAL), "id_transaccion"]) == set(s.loc[s.compra_en_sesion == 1, "id_transaccion"])
    sku_sets = s.productos_vistos.map(json.loads)
    checks["productos_vistos_validos"] = all(isinstance(v, list) and v and set(v).issubset(set(p.sku)) for v in sku_sets)
    for name, frame, field in [("pedidos", o, "fecha_compra"), ("sesiones", s, "fecha_sesion")]:
        joined = frame[frame.id_campana.notna()].merge(campaigns, on="id_campana", validate="many_to_one")
        checks[f"campanas_{name}_fechas"] = bool(((joined[field] >= joined.fecha_inicio) & (joined[field] <= joined.fecha_fin)).all())
    checks["sin_identificadores_directos"] = not any(
        col.lower() in {"nombre", "dni", "telefono", "correo", "email", "direccion", "nombre_completo"}
        for frame in tables.values() for col in frame.columns
    )
    nulls = {name: {k: int(v) for k, v in frame.isna().sum().items() if v} for name, frame in tables.items()}
    result = {
        "csv_sha256": {name: hashlib.sha256((DATA / f"{name}.csv").read_bytes()).hexdigest() for name in TABLES},
        "filas": {name: len(frame) for name, frame in tables.items()},
        "checks": checks, "nulos": nulls,
        "procedencia": {
            "declaracion_equipo": "El equipo declara origen B2C de Amarás.",
            "verificacion_independiente": False,
            "observacion": "Existen columnas nombre_simulado y otros nombres de simulación en archivos auxiliares, y coincidencias con registros generados previamente en la sesión. Los CSV no acreditan por sí mismos extracción, permiso o representatividad; no se certifica origen empresarial.",
            "exclusiones": ["SQLite", "features_segmentacion.csv", "validacion_externa_3m.csv", "transacciones.csv (vista redundante)"],
        },
        "limitaciones": [
            "No se incluyen no compradores: conversión y recompra son condicionales a la cohorte observada.",
            "No existe impresión o envío de campaña: clics de sesiones no equivalen a CTR de campaña.",
            "No hay NSE, costos, margen, inventario ni catálogo con aprobación firmada.",
            "Un ID seudónimo sigue siendo dato personal si permite reidentificación.",
        ],
    }
    if not all(checks.values()):
        raise ValueError(f"Auditoría fallida: {[k for k,v in checks.items() if not v]}")
    return result


def build_features(tables: dict[str, pd.DataFrame], cutoff: pd.Timestamp = CUTOFF) -> pd.DataFrame:
    c, p, o, d, s = (tables[k].copy() for k in TABLES[:5])
    o = o[o.fecha_compra <= cutoff]
    s = s[s.fecha_sesion <= cutoff]
    base = o.groupby("id_consumidora").agg(
        ultima_compra=("fecha_compra", "max"),
        frecuencia_compras=("id_transaccion", "nunique"),
        ticket_promedio=("monto_total", "mean"),
        gasto_historico=("monto_total", "sum"),
    )
    base["recencia_dias"] = (cutoff - base.pop("ultima_compra")).dt.days
    base["participacion_digital"] = o.assign(digital=o.canal.isin(DIGITAL)).groupby("id_consumidora").digital.mean()
    sessions = s.groupby("id_consumidora").agg(
        sesiones=("id_sesion", "size"), carritos=("agrego_carrito", "sum"),
        abandonos=("abandono_carrito", "sum"),
    )
    sessions["tasa_carrito"] = sessions.carritos.div(sessions.sesiones)
    # Explicitly zero when no opportunity exists; denominator columns are kept
    # in the analytical table so absence is not interpreted as measured success.
    sessions["tasa_abandono"] = sessions.abandonos.div(sessions.carritos.replace(0, np.nan)).fillna(0)
    base = base.join(sessions).fillna(0)
    details = d.merge(o[["id_transaccion", "id_consumidora"]], on="id_transaccion", validate="many_to_one")
    details = details.merge(p[["sku", "tipo_producto", "coleccion"]], on="sku", validate="many_to_one")
    base["descuento_medio"] = details.groupby("id_consumidora").descuento_pct.mean()
    base["mix_shampoo"] = details.assign(flag=details.tipo_producto.eq("Shampoo")).groupby("id_consumidora").flag.mean()
    treatment_types = {"Mascarilla", "Tratamiento", "Sérum", "Óleo", "Pre-shampoo", "Spray", "Crema para peinar"}
    base["mix_tratamiento"] = details.assign(flag=details.tipo_producto.isin(treatment_types)).groupby("id_consumidora").flag.mean()
    result = c.merge(base.reset_index(), on="id_consumidora", validate="one_to_one")
    if len(result) != len(c):
        raise ValueError("Hay perfiles sin historial al corte: implementar onboarding antes de segmentarlos.")
    if result[INPUTS].isna().any().any():
        raise ValueError("Hay entradas nulas: revisar captura de perfiles antes de entrenar.")
    result["coloracion"] = result.coloracion.astype(str)
    return result


def preprocessing() -> ColumnTransformer:
    return ColumnTransformer([
        ("log", Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("scale", RobustScaler())]), LOG),
        ("ratios", RobustScaler(), RATIOS),
        ("perfil", OneHotEncoder(handle_unknown="error", sparse_output=False), CAT),
    ], transformer_weights={"log": 1.0, "ratios": 1.0, "perfil": 0.8})


def metrics(x: np.ndarray, labels: np.ndarray) -> dict:
    counts = pd.Series(labels).value_counts()
    if len(counts) < 2 or len(counts) >= len(labels):
        return {"silueta": None, "davies_bouldin": None, "calinski_harabasz": None, "min_segmento_pct": float(counts.min()/len(labels))}
    return {
        "silueta": float(silhouette_score(x, labels, sample_size=min(1200, len(x)), random_state=SEED)),
        "davies_bouldin": float(davies_bouldin_score(x, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(x, labels)),
        "min_segmento_pct": float(counts.min() / len(labels)),
    }


def baseline_labels(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    scores = []
    for col in ["recencia_dias", "frecuencia_compras", "ticket_promedio"]:
        edges = np.unique(train[col].quantile([0.25, 0.5, 0.75]).values)
        value = np.searchsorted(edges, test[col], side="right") + 1
        scores.append(5-value if col == "recencia_dias" else value)
    total = sum(scores)
    return {
        "vigente_tipo_cabello": pd.Categorical(test.tipo_cabello, categories=sorted(train.tipo_cabello.unique())).codes,
        "RFM_cuartiles": np.digitize(total, [6, 9, 11]),
    }


def association_rules(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    orders = tables["ordenes"].query("fecha_compra <= @CUTOFF")
    basket = tables["detalle_transacciones"].merge(orders[["id_transaccion"]], on="id_transaccion")
    basket = basket.merge(tables["productos"][["sku", "coleccion"]], on="sku")
    sets = basket.groupby("id_transaccion").coleccion.agg(lambda x: sorted(set(x)))
    singles = Counter(v for group in sets for v in group)
    pairs = Counter(pair for group in sets for pair in combinations(group, 2))
    rows = []
    n = len(sets)
    for (a, b), count in pairs.items():
        for source, target in [(a, b), (b, a)]:
            support = count / n
            confidence = count / singles[source]
            lift = confidence / (singles[target] / n)
            if count >= 20 and lift > 1.05:
                rows.append(dict(antecedente=source, consecuente=target, soporte=support, confianza=confidence, lift=lift, canastas=count))
    return pd.DataFrame(rows, columns=["antecedente", "consecuente", "soporte", "confianza", "lift", "canastas"]).sort_values("lift", ascending=False)


def run() -> dict:
    OUT.mkdir(exist_ok=True)
    (ROOT / "figuras").mkdir(exist_ok=True)
    tables = load_data()
    quality = audit(tables)
    save_json(OUT / "auditoria.json", quality)
    f = build_features(tables)
    train_idx, hold_idx = train_test_split(np.arange(len(f)), test_size=0.2, random_state=SEED)
    train, hold = f.iloc[train_idx], f.iloc[hold_idx]
    prep = preprocessing().fit(train[INPUTS])
    ztrain, zhold = prep.transform(train[INPUTS]), prep.transform(hold[INPUTS])
    corr = train[LOG+RATIOS].corr(method="spearman")
    corr.to_csv(OUT / "correlaciones_spearman.csv")
    rows, pipelines = [], {}
    for name, labels in baseline_labels(train, train).items():
        rows.append({"modelo": name, "familia": "baseline", "k": int(len(set(labels))), **metrics(ztrain, labels), "ari_estabilidad": None})
    for family in ["KMeans", "GMM"]:
        for k in range(3, 8):
            estimator = (
                KMeans(n_clusters=k, n_init=20, random_state=SEED)
                if family == "KMeans" else
                GaussianMixture(n_components=k, covariance_type="diag", n_init=3, reg_covar=0.05, random_state=SEED)
            )
            pipeline = Pipeline([("preparacion", preprocessing()), ("modelo", estimator)]).fit(train[INPUTS])
            labels = pipeline.predict(train[INPUTS])
            stability = []
            for seed in range(SEED+1, SEED+6):
                subset = train.sample(frac=0.8, random_state=seed)
                other = clone(pipeline).set_params(modelo__random_state=seed).fit(subset[INPUTS])
                stability.append(adjusted_rand_score(labels, other.predict(train[INPUTS])))
            name = f"{family}_k{k}"
            rows.append({"modelo": name, "familia": family, "k": k, **metrics(ztrain, labels), "ari_estabilidad": float(np.mean(stability)), "ari_desv": float(np.std(stability))})
            pipelines[name] = pipeline
    comparison = pd.DataFrame(rows)
    # Selection is confined to development rows; holdout and future outcomes
    # are not consulted until this name has been locked.
    eligible = comparison[(comparison.familia != "baseline") & (comparison.min_segmento_pct >= 0.05)].copy()
    if eligible.empty:
        raise ValueError("Ningún candidato tiene todos sus segmentos con al menos 5% de la muestra.")
    eligible["criterio"] = eligible.silueta + 0.10 * eligible.ari_estabilidad
    champion_name = str(eligible.sort_values(["criterio", "modelo"], ascending=[False, True]).iloc[0].modelo)
    champion = pipelines[champion_name]
    hold_labels = champion.predict(hold[INPUTS])
    hold_metrics = metrics(zhold, hold_labels)
    for name, labels in baseline_labels(train, hold).items():
        for key, value in metrics(zhold, labels).items():
            comparison.loc[comparison.modelo == name, f"holdout_{key}"] = value
    for key, value in hold_metrics.items():
        comparison.loc[comparison.modelo == champion_name, f"holdout_{key}"] = value
    comparison.to_csv(OUT / "comparacion_modelos.csv", index=False)
    f["segmento"] = champion.predict(f[INPUTS])
    f["particion"] = "desarrollo"
    f.loc[f.index[hold_idx], "particion"] = "holdout"
    all_z = champion.named_steps["preparacion"].transform(f[INPUTS])
    silhouettes = silhouette_samples(all_z, f.segmento)
    distances = np.stack([
        np.linalg.norm(all_z - all_z[f.segmento == label].mean(axis=0), axis=1)
        for label in sorted(f.segmento.unique())
    ], axis=1)
    nearest = np.sort(distances, axis=1)
    if hasattr(champion.named_steps["modelo"], "predict_proba"):
        posterior = np.sort(champion.named_steps["modelo"].predict_proba(all_z), axis=1)
        f["margen_asignacion"] = posterior[:, -1] - posterior[:, -2]
    else:
        f["margen_asignacion"] = (nearest[:, 1] - nearest[:, 0]) / np.maximum(nearest[:, 1], 1e-9)
    f["silueta_individual"] = silhouettes
    f["atipico"] = distances.min(axis=1) > np.quantile(distances.min(axis=1), 0.95)
    f.to_csv(OUT / "consumidoras_segmentadas.csv", index=False)
    profile_rows = []
    segment_config = {}
    for label, group in f.groupby("segmento"):
        concern = str(group.preocupacion_principal.mode().iloc[0])
        hair = str(group.tipo_cabello.mode().iloc[0])
        frequency = float(group.frecuencia_compras.mean())
        digital_share = float(group.participacion_digital.mean())
        habit = "Recurrentes" if frequency >= 3 else "Ocasionales"
        channel = "digitales" if digital_share >= 0.5 else "omnicanal"
        name = f"S{label} · {habit} {channel}"
        profile_rows.append({
            "segmento": int(label), "nombre": name, "n": len(group),
            "participacion": len(group)/len(f), "recencia_mediana": float(group.recencia_dias.median()),
            "frecuencia_media": float(group.frecuencia_compras.mean()), "ticket_medio": float(group.ticket_promedio.mean()),
            "participacion_digital": digital_share,
            "cabello_modal": hair, "preocupacion_modal": concern,
            "contactables": int(group.consentimiento_marketing.sum()),
            "ambiguos": int((group.margen_asignacion < 0.10).sum()),
            "atipicos": int(group.atipico.sum()),
        })
        segment_config[str(label)] = {
            "nombre": name, "preocupacion": concern,
            "accion": f"Ofrecer diagnóstico de {concern.replace('_', ' ')} y rutina revisada; no prometer efectos médicos.",
            "responsable": "CRM y especialista de marca", "canal": "WhatsApp con consentimiento o asesor en sesión",
            "kpi": "Conversión por persona elegible en piloto aleatorizado",
        }
    profiles = pd.DataFrame(profile_rows)
    profiles.to_csv(OUT / "perfiles_segmentos.csv", index=False)
    rules = association_rules(tables)
    rules.to_csv(OUT / "reglas_asociacion.csv", index=False)
    future = tables["ordenes"].query("'2025-10-01' <= fecha_compra <= '2025-12-31'")
    future_by_customer = future.groupby("id_consumidora").agg(ventas_3m=("monto_total", "sum"), ordenes_3m=("id_transaccion", "nunique"))
    external = f[["id_consumidora", "segmento", "rango_edad", "macrozona"]].merge(future_by_customer, on="id_consumidora", how="left").fillna({"ventas_3m": 0, "ordenes_3m": 0})
    external["recompra_3m"] = (external.ordenes_3m > 0).astype(int)
    external.to_csv(OUT / "validacion_futura_reconstruida.csv", index=False)
    external_summary = external.groupby("segmento").agg(n=("id_consumidora", "size"), ventas_medias_3m=("ventas_3m", "mean"), recompra_3m=("recompra_3m", "mean"))
    rng = np.random.default_rng(SEED)
    for label, group in external.groupby("segmento"):
        bootstrap = rng.choice(group.ventas_3m.to_numpy(), size=(1000, len(group)), replace=True).mean(axis=1)
        external_summary.loc[label, "ventas_ic95_inf"] = np.quantile(bootstrap, 0.025)
        external_summary.loc[label, "ventas_ic95_sup"] = np.quantile(bootstrap, 0.975)
    external_summary.to_csv(OUT / "validacion_por_segmento.csv")
    tests = {
        "kruskal_ventas_3m_p": float(kruskal(*(g.ventas_3m.to_numpy() for _, g in external.groupby("segmento"))).pvalue),
        "chi2_recompra_p": float(chi2_contingency(pd.crosstab(external.segmento, external.recompra_3m)).pvalue),
        "lectura": "Asociaciones exploratorias, no efecto causal; no se seleccionó modelo con estos resultados.",
    }
    bias = []
    for attribute in ["rango_edad", "macrozona"]:
        contingency = pd.crosstab(f[attribute], f.segmento)
        nmi = normalized_mutual_info_score(f[attribute], f.segmento)
        for value, group in f.groupby(attribute):
            dist = group.segmento.value_counts(normalize=True)
            population = f.segmento.value_counts(normalize=True)
            bias.append({
                "atributo": attribute, "grupo": value, "n": len(group), "NMI_segmento": nmi,
                "max_desvio_pp": float((dist.reindex(population.index, fill_value=0)-population).abs().max()*100),
                "contactables_pct": float(group.consentimiento_marketing.mean()),
                "cobertura_asesor": 1.0,
            })
    pd.DataFrame(bias).to_csv(OUT / "auditoria_sesgo.csv", index=False)
    projected = PCA(n_components=2, random_state=SEED).fit(all_z)
    coords = projected.transform(all_z)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(coords[:, 0], coords[:, 1], c=f.segmento, cmap="Set2", s=8, alpha=0.5)
    axes[0].set(title=f"PCA descriptivo ({projected.explained_variance_ratio_.sum():.0%} de varianza)", xlabel="Componente 1", ylabel="Componente 2")
    axes[1].bar(profiles.segmento.astype(str), profiles.n, color="#b11f4b")
    axes[1].set(title="Tamaño operable de segmentos", xlabel="Segmento", ylabel="Consumidoras")
    fig.tight_layout()
    fig.savefig(ROOT / "figuras" / "segmentos.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for family, group in comparison[comparison.familia != "baseline"].groupby("familia"):
        ax.plot(group.k, group.silueta, marker="o", label=family)
    ax.set(xlabel="Número de segmentos", ylabel="Silueta (desarrollo)", title="Selección sin consultar el periodo futuro")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figuras" / "seleccion.png", dpi=170)
    plt.close(fig)
    model_dir = ROOT / "artefactos"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(champion, model_dir / "pipeline.joblib")
    tables["productos"].to_csv(model_dir / "catalogo.csv", index=False)
    rules.to_csv(model_dir / "reglas.csv", index=False)
    save_json(model_dir / "segmentos.json", segment_config)
    ranges = {col: {"min": float(f[col].min()), "max": float(f[col].max())} for col in LOG+RATIOS}
    config = {
        "modalidad": "segmentacion", "modelo": champion_name, "seed": SEED,
        "fecha_corte": str(CUTOFF.date()), "campos": INPUTS, "numericos": ranges,
        "categoricos": {col: sorted(f[col].unique().tolist()) for col in CAT},
        "segmentos": segment_config, "catalogo_aprobado_por_marca": False,
        "version_modelo": hashlib.sha256((model_dir / "pipeline.joblib").read_bytes()).hexdigest()[:12],
    }
    save_json(ROOT / "config_app.json", config)
    summary = {
        "campeon": champion_name, "n_desarrollo": len(train), "n_holdout": len(hold),
        "holdout": hold_metrics, "pruebas_externas": tests,
        "features": INPUTS, "reglas_validas": len(rules),
        "n_ambiguos": int((f.margen_asignacion < 0.10).sum()),
        "n_atipicos": int(f.atipico.sum()),
        "n_futuros": len(future), "n_recompradoras": int(external.recompra_3m.sum()),
        "conversion_historica_sesiones": float(tables["interacciones"].compra_en_sesion.mean()),
        "correlaciones_altas": [{"a": a, "b": b, "rho": float(corr.loc[a, b])} for i,a in enumerate(corr) for b in corr.columns[i+1:] if abs(corr.loc[a,b]) > 0.85],
        "seleccion": "Mayor silueta + 0.10×ARI medio en desarrollo, con mínimo 5% por segmento; cinco submuestras al 80%. Holdout de 500 perfiles no usado para elegir.",
        "advertencia": "Asignación a perfiles con historial previo; sin historial se usa diagnóstico, no un segmento fabricado.",
    }
    save_json(OUT / "resumen.json", summary)
    register_mlflow(pipelines, comparison, train, champion_name)
    print(comparison.round(4).to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def register_mlflow(pipelines: dict, comparison: pd.DataFrame, train: pd.DataFrame, name: str) -> None:
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("grupo3-amaras")
    champion_uri = None
    for row in comparison.to_dict("records"):
        with mlflow.start_run(run_name=row["modelo"]):
            mlflow.log_params({"enfoque": row["modelo"], "seed": SEED, "corte": str(CUTOFF.date())})
            mlflow.log_metrics({key: float(row[key]) for key in ["silueta", "davies_bouldin", "calinski_harabasz", "min_segmento_pct", "ari_estabilidad"] if pd.notna(row.get(key))})
            if row["modelo"] == name:
                pipeline = pipelines[name]
                # The public package intentionally omits input examples: the
                # guide's default would publish individual training records.
                info = mlflow.sklearn.log_model(
                    pipeline, name="pipeline",
                    signature=infer_signature(train[INPUTS], pipeline.predict(train[INPUTS])),
                    pip_requirements=["scikit-learn==1.7.2", "numpy==2.3.5", "pandas==2.3.3", "scipy==1.16.3", "mlflow==3.6.0"],
                )
                champion_uri = info.model_uri
    if champion_uri is None:
        raise RuntimeError("No se registró el campeón.")
    version = mlflow.register_model(champion_uri, "grupo3-amaras")
    MlflowClient().set_registered_model_alias("grupo3-amaras", "champion", version.version)
    destination = ROOT / "modelo"
    with tempfile.TemporaryDirectory(prefix="amaras-model-export-") as temp:
        exported = mlflow.artifacts.download_artifacts(artifact_uri=champion_uri, dst_path=temp)
        shutil.copytree(exported, destination, dirs_exist_ok=True)
    save_json(OUT / "registro_mlflow.json", {"nombre": "grupo3-amaras", "alias": "champion", "version": version.version, "uri": champion_uri})


if __name__ == "__main__":
    run()
