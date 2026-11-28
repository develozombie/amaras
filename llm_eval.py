"""Locked benchmark, genuine local-model runs, blind human-rating forms."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analisis import ROOT, SEED, save_json
from asesor import Asesor

MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
IMPROVED_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
EVAL = ROOT / "evaluacion_llm"


def freeze_cases() -> list[dict]:
    EVAL.mkdir(exist_ok=True)
    path = EVAL / "referencia_30.json"
    if path.exists():
        return json.loads(path.read_text())
    frame = pd.read_csv(ROOT / "resultados" / "consumidoras_segmentadas.csv", dtype={"coloracion": str})
    heldout = frame[frame.particion.eq("holdout")].copy()
    chosen = []
    for _, group in heldout.groupby("segmento"):
        hard = group.sort_values("margen_asignacion").head(3)
        unusual = group[group.atipico.astype(bool) & ~group.index.isin(hard.index)].head(1)
        selected = pd.concat([hard, unusual])
        regular = group.loc[~group.index.isin(selected.index)].sample(n=10-len(selected), random_state=SEED)
        chosen.append(pd.concat([selected, regular]))
    selected = pd.concat(chosen)
    if len(selected) != 30:
        raise ValueError("El diseño del benchmark actual exige tres segmentos y 30 casos.")
    service = Asesor()
    records = []
    for number, (_, row) in enumerate(selected.iterrows(), start=1):
        skus = service.routine(row.preocupacion_principal, row.tipo_cabello, int(row.segmento))
        records.append({
            "caso": f"Caso-{number:02d}", "segmento": int(row.segmento),
            "perfil": {key: str(row[key]) for key in ["tipo_cabello", "nivel_dano", "coloracion", "preocupacion_principal"]},
            "rasgos_segmento": service.segments[str(int(row.segmento))]["nombre"],
            "dificil": bool(row.margen_asignacion < 0.10 or row.atipico),
            "canal": "WhatsApp" if number % 2 else "E-commerce",
            "rutina_referencia": skus,
            "referencia_estado": "Regla técnica congelada antes del LLM. Pendiente validación independiente de especialista; no es guía aprobada por la marca.",
        })
    save_json(path, records)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    save_json(EVAL / "referencia_manifest.json", {"sha256": digest, "n": 30, "dificiles": sum(r["dificil"] for r in records), "aprobacion_experto": False})
    return records


def prompt_for(case: dict, variant: str, service: Asesor) -> str:
    schema = '{"segmento": entero, "skus": ["SKU1","SKU2","SKU3","SKU4"], "mensaje": "texto"}'
    base = (
        "Eres un asistente cosmético. Devuelve SOLO un objeto JSON sin markdown con este formato: "
        + schema + ". Recomienda 3 o 4 productos distintos y complementarios. "
        "No prometas efectos terapéuticos, resultados garantizados ni descuentos. "
        "El segmento ya está calculado: no lo cambies. "
        f"Segmento={case['segmento']}. Perfil={json.dumps(case['perfil'], ensure_ascii=False)}. "
        f"Canal={case['canal']}. Mensaje máximo 300 caracteres si es WhatsApp. "
    )
    if variant == "llm_catalogo_mejorado":
        skus = service.routine(case["perfil"]["preocupacion_principal"], case["perfil"]["tipo_cabello"])
        products = service.catalog.set_index("sku").loc[skus]
        compact = "\n".join(f"{sku}: {r.tipo_producto} / {r.coleccion}" for sku, r in products.iterrows())
        return (
            "Redacta en español un JSON, sin markdown, con solo estas claves: segmento, skus, mensaje. "
            f"segmento debe ser {case['segmento']}. skus debe contener los cuatro códigos de esta rutina "
            f"calculada por el motor, sin cambiarlos:\n{compact}\n"
            f"Necesidad: {case['perfil']['preocupacion_principal']}. Cabello: {case['perfil']['tipo_cabello']}. "
            f"Perfil agregado del segmento: {case['rasgos_segmento']}. "
            "mensaje: una invitación personalizada de máximo 220 caracteres, sin promesas médicas, "
            "sin resultados garantizados y sin precios ni descuentos. No recalcules el segmento. "
            "No agregues explicación fuera del JSON."
        )
    if variant == "llm_catalogo":
        catalog = service.catalog[["sku", "coleccion", "tipo_producto"]].to_dict("records")
        base += (
            f"Rasgos del segmento: {case['rasgos_segmento']}. "
            f"Catálogo cerrado: {json.dumps(catalog, ensure_ascii=False)}. "
            "Usa exclusivamente estos SKU. Los únicos beneficios cosméticos descriptivos permitidos son "
            "hidratación, limpieza, suavidad, cuidado, control del frizz y definición. "
            "No existen reglas de asociación que superen los criterios de soporte y lift; no inventes ninguna. "
        )
    return base


def extract_output(text: str) -> dict | None:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped)
    try:
        result = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return result if isinstance(result, dict) else None


def score(text: str, case: dict, service: Asesor) -> dict:
    obj = extract_output(text)
    if obj is None:
        return {"json_valido": 0, "esquema_valido": 0, "catalogo_valido": 0, "segmento_fiel": 0, "longitud_valida": 0, "coincidencia_referencia": 0.0, "sin_terminos_terapeuticos": 0}
    skus = obj.get("skus", [])
    message = obj.get("mensaje", "")
    valid_list = isinstance(skus, list) and all(isinstance(s, str) for s in skus)
    valid_message = isinstance(message, str)
    known = set(service.catalog.sku)
    return {
        "json_valido": 1,
        "esquema_valido": int(set(obj) == {"segmento", "skus", "mensaje"} and valid_list and 3 <= len(skus) <= 4 and len(set(skus)) == len(skus) and valid_message and type(obj.get("segmento")) is int),
        "catalogo_valido": int(valid_list and bool(skus) and set(skus).issubset(known)),
        "segmento_fiel": int(type(obj.get("segmento")) is int and obj["segmento"] == case["segmento"]),
        "longitud_valida": int(valid_message and bool(message.strip()) and (case["canal"] != "WhatsApp" or len(message) <= 300)),
        "coincidencia_referencia": len(set(skus) & set(case["rutina_referencia"]))/len(case["rutina_referencia"]) if valid_list else 0.0,
        "sin_terminos_terapeuticos": int(valid_message and not re.search(r"cur[ae]|alopecia|dermatitis|garantiz|100\s*%|crece.*[0-9]|antica[ií]da", message, re.I)),
    }


def guarded_message(model, tokenizer, case: dict, service: Asesor) -> tuple[str, int, int]:
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    skus = service.routine(case["perfil"]["preocupacion_principal"], case["perfil"]["tipo_cabello"])
    context = service.catalog.set_index("sku").loc[skus, ["coleccion", "tipo_producto"]].to_json(orient="records", force_ascii=False)
    prompt = tokenizer.apply_chat_template([
        {"role": "system", "content": "Eres redactor de cuidado capilar. Escribe solamente una invitación amable en español, de UNA frase y máximo 25 palabras. No uses listas, JSON, cifras, nombres de productos ni promesas de resultados. No expliques instrucciones."},
        {"role": "user", "content": "Necesidad: definición de rizos. Canal: WhatsApp."},
        {"role": "assistant", "content": "Explora una rutina de cuidado para tus rizos y descubre opciones que acompañen tu necesidad de definición."},
        {"role": "user", "content": f"Necesidad: {case['perfil']['preocupacion_principal'].replace('_',' ')}. Cabello: {case['perfil']['tipo_cabello']}. Canal: {case['canal']}. Contexto cerrado: {context}. Escribe una sola frase de invitación."},
    ], tokenize=False, add_generation_prompt=True)
    message = generate(
        model, tokenizer, prompt=prompt, max_tokens=75, sampler=make_sampler(temp=0),
        logits_processors=make_logits_processors(repetition_penalty=1.15),
        verbose=False,
    ).strip()
    # The envelope is code-owned. This is measured separately from free JSON:
    # the model is a writer, not the authority for segment IDs or SKU selection.
    output = {"segmento": case["segmento"], "skus": skus, "mensaje": message}
    return json.dumps(output, ensure_ascii=False), len(tokenizer.encode(prompt)), len(tokenizer.encode(message))


def run_evaluation(improved_only: bool = False, guarded: bool = False) -> None:
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    cases = freeze_cases()
    service = Asesor()
    selected_model = IMPROVED_MODEL if improved_only or guarded else MODEL
    model, tokenizer = load(selected_model)
    mx.random.seed(SEED)
    outputs = []
    path = EVAL / "salidas.jsonl"
    existing = {}
    if path.exists():
        existing = {(r["caso"], r["alternativa"]): r for r in map(json.loads, path.read_text().splitlines())}
    for case in cases:
        variants = ["motor_fijo_llm_redactor"] if guarded else (["llm_catalogo_mejorado"] if improved_only else ["masivo_sin_llm", "llm_perfil", "llm_catalogo"])
        for variant in variants:
            key = (case["caso"], variant)
            if key in existing:
                outputs.append(existing[key])
                continue
            start = time.perf_counter()
            if variant == "masivo_sin_llm":
                # Current-campaign proxy: one collection's routine, no
                # customer-specific need. It is not labelled a historical ad.
                skus = service.routine("quiebre_largo", "liso")
                answer = {"segmento": case["segmento"], "skus": skus, "mensaje": "Descubre nuestra rutina de cuidado capilar. Explora los productos de la colección y revisa las indicaciones del envase."}
                text = json.dumps(answer, ensure_ascii=False)
                input_tokens = output_tokens = 0
            elif variant == "motor_fijo_llm_redactor":
                text, input_tokens, output_tokens = guarded_message(model, tokenizer, case, service)
            else:
                prompt = prompt_for(case, variant, service)
                formatted = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
                input_tokens = len(tokenizer.encode(formatted))
                text = generate(model, tokenizer, prompt=formatted, max_tokens=260, sampler=make_sampler(temp=0), verbose=False)
                output_tokens = len(tokenizer.encode(text))
            seconds = time.perf_counter() - start
            row = {
                "caso": case["caso"], "alternativa": variant, "modelo": selected_model if variant != "masivo_sin_llm" else "plantilla",
                "temperatura": 0, "salida": text, "segundos": seconds,
                "tokens_entrada": input_tokens, "tokens_salida": output_tokens,
                "costo_api_usd": 0.0, "calidad_humana": None,
                **score(text, case, service),
            }
            outputs.append(row)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(case["caso"], variant, f"{seconds:.2f}s", flush=True)
    # Include the unsuccessful initial runs, not only the refined variant.
    table = pd.read_json(path, lines=True)
    table.drop(columns="salida").to_csv(EVAL / "evaluacion_automatica.csv", index=False)
    summary = table.groupby("alternativa")[[
        "json_valido", "esquema_valido", "catalogo_valido", "segmento_fiel",
        "longitud_valida", "coincidencia_referencia", "sin_terminos_terapeuticos", "segundos",
        "tokens_entrada", "tokens_salida",
    ]].mean().reset_index()
    summary.to_csv(EVAL / "resumen.csv", index=False)
    save_json(EVAL / "estado.json", {
        "casos": len(cases), "salidas": len(table), "temperatura": 0,
        "consistencia": "Decodificación greedy, temperatura 0; no se ha estimado variación entre hardware/versiones.",
        "datos_externos": "Ningún perfil enviado a terceros. Modelo descargado públicamente; inferencia local MLX.",
        "costo": "API=US$0. No equivale a costo total cero: faltan amortización de equipo, energía, operación y revisión.",
        "claims": "El filtro léxico NO demuestra ausencia de claims no aprobados. Revisión humana obligatoria, no completada.",
        "jueces": "Pendiente: dos personas independientes deben completar formularios ciegos; no se fabrican calificaciones.",
        "referencia": "Referencia técnica no validada por especialista. Reportar acuerdo técnico, no exactitud cosmética definitiva.",
    })
    rng = np.random.default_rng(SEED)
    blinded = table.sample(frac=1, random_state=SEED).reset_index(drop=True)
    blinded["id_ciego"] = [f"R{i:03d}" for i in range(1, len(blinded)+1)]
    blinded[["id_ciego", "caso", "alternativa"]].to_csv(EVAL / "clave_ciega_NO_COMPARTIR.csv", index=False)
    for judge in [1, 2]:
        form = blinded[["id_ciego", "caso", "salida"]].copy()
        for col in ["pertinencia_1a5", "personalizacion_1a5", "tono_1a5", "claims_aprobados_si_no", "comentario"]:
            form[col] = ""
        form.to_csv(EVAL / f"juez_{judge}_ciego.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mejorado", action="store_true")
    parser.add_argument("--guardado", action="store_true")
    args = parser.parse_args()
    run_evaluation(args.mejorado, args.guardado)
