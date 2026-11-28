"""Segmentación de consumidoras de Amarás: interfaz Gradio sobre el modelo exportado."""

import csv
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import mlflow.pyfunc
import pandas as pd

RAIZ = Path(__file__).resolve().parent
os.chdir(RAIZ)

CONFIG = json.loads((RAIZ / "config_app.json").read_text(encoding="utf-8"))
CAMPOS = CONFIG["campos"]
COLUMNAS = [campo["columna"] for campo in CAMPOS]
SEGMENTOS = CONFIG["segmentos"]
REGISTRO = RAIZ / "inferencias.csv"
BLOQUEO = threading.Lock()
MODELO = mlflow.pyfunc.load_model("modelo")


def fila_para_modelo(valores):
    fila = {}
    for campo, valor in zip(CAMPOS, valores):
        fila[campo["columna"]] = float(valor) if campo["tipo"] == "numero" else str(valor)
    return pd.DataFrame([fila], columns=COLUMNAS)


def registrar(estado, segmento, latencia_ms, valores):
    with BLOQUEO:
        es_nuevo = not REGISTRO.exists()
        with REGISTRO.open("a", newline="", encoding="utf-8") as archivo:
            escritor = csv.writer(archivo)
            if es_nuevo:
                escritor.writerow(["fecha_hora", "estado", "segmento", "latencia_ms", *COLUMNAS])
            escritor.writerow([datetime.now().isoformat(timespec="seconds"), estado, segmento,
                               round(latencia_ms, 1), *valores])


def predecir(*valores):
    inicio = time.perf_counter()
    try:
        segmento = int(MODELO.predict(fila_para_modelo(valores))[0])
        info = SEGMENTOS[str(segmento)]
        resultado = (info["nombre"], info["accion"])
        estado, registro_segmento = "ok", segmento
    except Exception as error:
        resultado = ("No se pudo calcular el segmento",
                     f"Revise los datos ingresados. Detalle técnico: {error}")
        estado, registro_segmento = f"error:{type(error).__name__}", ""
    registrar(estado, registro_segmento, (time.perf_counter() - inicio) * 1000, valores)
    return resultado


def construir_interfaz():
    entradas = []
    with gr.Blocks(title=CONFIG["titulo"]) as demo:
        gr.Markdown(f"# {CONFIG['titulo']}\n{CONFIG['descripcion']}")
        with gr.Row():
            with gr.Column():
                for campo in CAMPOS:
                    if campo["tipo"] == "numero":
                        rango = CONFIG["numericos"].get(campo["columna"], {})
                        componente = gr.Number(label=campo["etiqueta"], value=campo["valor"],
                                               minimum=rango.get("min"), maximum=rango.get("max"))
                    else:
                        componente = gr.Dropdown(label=campo["etiqueta"], choices=campo["opciones"],
                                                 value=campo["valor"])
                    entradas.append(componente)
                boton = gr.Button("Segmentar consumidora", variant="primary")
            with gr.Column():
                segmento = gr.Textbox(label="Segmento", interactive=False)
                accion = gr.Textbox(label="Acción sugerida", interactive=False, lines=3)
        boton.click(predecir, entradas, [segmento, accion], api_name="predecir")
    return demo


if __name__ == "__main__":
    construir_interfaz().launch(server_name="0.0.0.0", server_port=7860)
