"""Local Gradio client/API. Public sharing is intentionally disabled."""

import base64
import json
import os
import time
from datetime import datetime

import gradio as gr
from dotenv import dotenv_values

from analisis import INPUTS, ROOT
from asesor import Asesor, log_inference
from chatbot import ChatbotAmaras
from llm_gemini import model_chain, settings as gemini_settings
from llm_local import local_model, run_local

SERVICE = Asesor()
INTERNAL_ENABLED = os.environ.get(
    "AMARAS_MODO_INTERNO", dotenv_values(ROOT / ".env").get("AMARAS_MODO_INTERNO", "0"),
) == "1"
if os.environ.get("CODESPACES") == "true" and INTERNAL_ENABLED:
    raise RuntimeError("La vista interna no tiene autenticación y no puede habilitarse en Codespaces.")
CHAT = ChatbotAmaras(internal_enabled=INTERNAL_ENABLED)
DEFAULT = {
    "recencia_dias": 60, "frecuencia_compras": 3, "ticket_promedio": 30,
    "sesiones": 8, "participacion_digital": 0.5, "tasa_carrito": 0.25,
    "tasa_abandono": 0.4, "descuento_medio": 0.05, "mix_tratamiento": 0.4,
    "mix_shampoo": 0.3, "tipo_cabello": "rizado", "nivel_dano": "medio",
    "coloracion": "0", "preocupacion_principal": "definicion_rizos",
}
LABELS = {
    "recencia_dias": "Días desde la última compra", "frecuencia_compras": "Compras al corte",
    "ticket_promedio": "Ticket promedio (S/)", "sesiones": "Sesiones al corte",
    "participacion_digital": "Proporción de compras digitales", "tasa_carrito": "Sesiones con carrito / sesiones",
    "tasa_abandono": "Carritos abandonados / carritos", "descuento_medio": "Descuento promedio (0–1)",
    "mix_tratamiento": "Mix de cuidados complementarios (0–1)", "mix_shampoo": "Mix de shampoo (0–1)",
    "tipo_cabello": "Tipo de cabello", "nivel_dano": "Daño declarado",
    "coloracion": "Coloración (0 = no, 1 = sí)", "preocupacion_principal": "Necesidad principal",
}

CSS = """
:root {
  color-scheme: light;
  --cp-bg: #f7f4ef;
  --cp-bg-elevated: #fcfbf8;
  --cp-surface: #ffffff;
  --cp-surface-soft: #f5f5f5;
  --cp-border: #dedede;
  --cp-border-strong: #919191;
  --cp-text: #242424;
  --cp-text-muted: #5c5c5c;
  --cp-text-soft: #6f6f6f;
  --cp-accent: #b11f4b;
  --cp-accent-hover: #9a1a41;
  --cp-accent-soft: rgba(177, 31, 75, 0.08);
  --cp-accent-fg: #ffffff;
  --cp-success: #16a34a;
  --cp-danger: #dc2626;
  --cp-warning: #f59e0b;
  --cp-link: #0078d4;
  --cp-shadow: 0 18px 48px rgba(0, 0, 0, 0.12);
  --cp-overlay: rgba(255, 255, 255, 0.8);
  --cp-panel: rgba(255, 255, 255, 0.86);
  --cp-panel-strong: rgba(255, 255, 255, 0.96);
  --cp-sheen: rgba(255, 255, 255, 0.55);
  --cp-highlight: rgba(177, 31, 75, 0.12);
}
html[data-theme="dark"] {
  color-scheme: dark;
  --cp-bg: #3d3b3a;
  --cp-bg-elevated: #343231;
  --cp-surface: #292929;
  --cp-surface-soft: #2e2e2e;
  --cp-border: #474747;
  --cp-border-strong: #5f5f5f;
  --cp-text: #dedede;
  --cp-text-muted: #919191;
  --cp-text-soft: #b0b0b0;
  --cp-accent: #fd8ea1;
  --cp-accent-hover: #fb7b91;
  --cp-accent-soft: rgba(253, 142, 161, 0.14);
  --cp-accent-fg: #1a1a1a;
  --cp-success: #4ade80;
  --cp-danger: #f87171;
  --cp-warning: #fbbf24;
  --cp-link: #4da6ff;
  --cp-shadow: 0 18px 48px rgba(0, 0, 0, 0.32);
  --cp-overlay: rgba(41, 41, 41, 0.88);
  --cp-panel: rgba(41, 41, 41, 0.72);
  --cp-panel-strong: rgba(41, 41, 41, 0.96);
  --cp-sheen: rgba(255, 255, 255, 0.04);
  --cp-highlight: rgba(253, 142, 161, 0.12);
}
.gradio-container {background:var(--cp-bg)!important;color:var(--cp-text)!important;
font-family:"Segoe UI",Aptos,Calibri,-apple-system,BlinkMacSystemFont,sans-serif!important;max-width:1280px!important}
.gradio-container .block {border-color:var(--cp-border)!important;border-radius:10px!important}
.gradio-container button.primary {background:var(--cp-accent)!important;color:var(--cp-accent-fg)!important}
.gradio-container button[role="tab"][aria-selected="true"] {color:var(--cp-accent)!important;border-color:var(--cp-accent)!important}
.gradio-container .json-node {
  --key-color:var(--cp-text);--string-color:var(--cp-accent);
  --number-color:var(--cp-text);--text-color:var(--cp-text);
  --bracket-color:var(--cp-text-muted);--square-bracket-color:var(--cp-text-muted);
  --punctuation-color:var(--cp-text-muted);--line-number-color:var(--cp-text-muted);
  --separator-color:var(--cp-border);
}
.gradio-container a {color:var(--cp-link)!important}
.amaras-header {padding:28px 32px;background:var(--cp-bg-elevated);border:1px solid var(--cp-border);border-radius:16px;margin-bottom:16px}
.amaras-brand {display:flex;align-items:center;justify-content:space-between;gap:24px;flex-wrap:wrap}
.amaras-logo {width:186px;height:42px}
.amaras-label {font-size:12px;letter-spacing:1.5px;text-transform:uppercase;color:var(--cp-text-muted)}
.amaras-hero {display:flex;align-items:center;justify-content:space-between;gap:32px;margin-top:32px}
.amaras-hero h1 {font-size:40px;line-height:1.15;letter-spacing:-1px;color:var(--cp-text);margin:0 0 16px}
.amaras-hero h1 span {color:var(--cp-accent)}
.amaras-hero p {max-width:640px;font-size:17px;line-height:1.6;color:var(--cp-text-muted);margin:0}
.amaras-leaf {width:116px;min-width:80px;color:var(--cp-accent)}
.amaras-steps {display:flex;gap:12px;flex-wrap:wrap;margin-top:24px}
.amaras-steps span {padding:8px 12px;border:1px solid var(--cp-border);border-radius:10px;font-size:13px;color:var(--cp-text-muted)}
.amaras-credit {font-size:12px;color:var(--cp-text-soft);margin-top:16px}
html[data-theme="dark"] .amaras-logo {filter:brightness(0) invert(1)}
@media(max-width:640px) {
  .amaras-header {padding:24px 20px}
  .amaras-hero {margin-top:24px;gap:12px}
  .amaras-hero h1 {font-size:30px}
  .amaras-leaf {display:none}
  .amaras-label {font-size:10px}
}
"""
HEAD = """<script>
(() => {
  const param = new URLSearchParams(window.location.search).get("scoutTheme");
  const theme = param || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  document.documentElement.setAttribute("data-theme", theme);
})();
</script>"""


def infer_api(payload: str, channel: str) -> dict:
    start = time.perf_counter()
    try:
        return SERVICE.predict(json.loads(payload), channel)
    except (ValueError, TypeError) as error:
        log_inference({"version_modelo": SERVICE.config["version_modelo"]}, time.perf_counter()-start, f"rechazada:{type(error).__name__}")
        raise gr.Error(f"Consulta rechazada: {error}") from error


def infer_form(*values):
    payload = dict(zip(INPUTS, values[:-1]))
    result = infer_api(json.dumps(payload), values[-1])
    summary = f"### {result['nombre']}\n{result['accion']}\n\n**Margen de asignación:** {result['margen_asignacion']:.3f}. "
    summary += "**Revisar asignación ambigua.**" if result["revision_asignacion"] else "Asignación dentro del dominio validado."
    summary += f"\n\n{result['borrador']}\n\n**{result['publicacion']}**"
    products = [[p["tipo_producto"], p["coleccion"], p["nombre_producto"], p["sku"]] for p in result["rutina"]]
    return summary, products, result


def predict_fields(*values):
    payload = dict(zip(INPUTS, values, strict=True))
    return infer_api(json.dumps(payload), "WhatsApp")


def redact_local(payload: str, channel: str) -> dict:
    from llm_eval import extract_output, guarded_message, score

    result = infer_api(payload, channel)
    data = json.loads(payload)
    case = {
        "segmento": result["segmento"], "rasgos_segmento": result["nombre"],
        "perfil": {key: data[key] for key in ["tipo_cabello", "nivel_dano", "coloracion", "preocupacion_principal"]},
        "canal": channel, "rutina_referencia": [r["sku"] for r in result["rutina"]],
    }
    def generate_draft():
        model, tokenizer = local_model()
        return guarded_message(model, tokenizer, case, SERVICE)

    try:
        text, _, _ = run_local(generate_draft)
    except (ImportError, OSError) as error:
        raise gr.Error("Modelo local no disponible. Ejecutar primero llm_eval.py --mejorado; no se ha generado texto.") from error
    scores = score(text, case, SERVICE)
    safe = all(scores[key] == 1 for key in ["esquema_valido", "catalogo_valido", "segmento_fiel", "longitud_valida", "sin_terminos_terapeuticos"])
    return {
        "estado": "BORRADOR: revisión humana obligatoria" if safe else "BLOQUEADO: falló validación automática, usar plantilla revisada",
        "validaciones": scores, "salida_no_publicable": extract_output(text) or {"texto": text},
        "nota": "El filtro léxico no certifica claims aprobados. No se envían mensajes ni se ejecutan compras.",
    }


def reset_chat():
    return "", [], {}, [], "Aún no se ha realizado una consulta al LLM.", {}


def gemini_notice():
    key, model = gemini_settings()
    if not key:
        return (
            f"### Configura Gemini · {model}\nAbre **.env**, completa **GEMINI_API_KEY** con una clave nueva, "
            "guarda y actualiza esta página. La clave no se muestra y no hay reemplazo automático por Qwen."
        )
    chain = " → ".join(f"`{candidate}`" for candidate in model_chain(model))
    return (
        f"**Cadena Gemini:** {chain}. Los respaldos se usan solo ante HTTP 503 o 504, "
        "con una llamada por modelo. La presencia de la clave no certifica acceso ni cuota."
    )


def chat_turn(message, history, state, customer_id=None):
    try:
        result = CHAT.answer(message, history or [], state, customer_id)
    except (ValueError, RuntimeError) as error:
        raise gr.Error(str(error)) from error
    trace = result["trazabilidad"]
    profile = result["estado"]["perfil"]
    info = (
        f"**LLM que respondió:** `{trace['modelo']}` · {trace['segundos_generacion']:.2f} s  \n"
        f"**Tokens:** {trace['tokens_entrada']} entrada / {trace['tokens_salida']} salida  \n"
        f"**Fuentes:** {', '.join(trace['fuentes_csv'])}  \n"
        f"**Perfil utilizado:** {profile.get('tipo_cabello', 'por indicar')} · "
        f"{profile.get('preocupacion_principal', 'necesidad por indicar').replace('_', ' ')}"
    )
    if not trace["llm_invocado"]:
        info = "**Compra de demostración:** flujo local, sin llamada al LLM ni creación de pedido real."
    info += f"\n\n**RAG:** {trace['rag_documentos_catalogo']} documentos de producto indexados localmente."
    if profile.get("necesidades"):
        info += "\n\n**Necesidades recordadas:** " + ", ".join(
            need.replace("_", " ") for need in profile["necesidades"]
        ) + "."
    for field, label in [("coloracion", "Coloración"), ("uso_calor", "Uso de calor")]:
        if profile.get(field) in {"si", "no"}:
            info += f"  \n**{label}:** {'sí' if profile[field] == 'si' else 'no'}."
    for doc in trace["rag_fuentes_publicas"]:
        info += f"\n\n**[{doc['id']}] {doc['coleccion']}** · relevancia {doc['score']:.3f}  \n{doc['text']}"
    if result["datos"]:
        data = result["datos"]
        info += (
            f"\n\n**{data['segmento']}** · corte {SERVICE.config['fecha_corte']}  \n"
            f"Compras: **{data['compras_al_corte']}** · "
            f"ticket medio: **S/ {data['ticket_promedio_soles']:.2f}** · "
            f"gasto: **S/ {data['gasto_al_corte_soles']:.2f}**"
        )
        for purchase in data["ultimas_compras"]:
            names = ", ".join(p["nombre_producto"] for p in purchase["productos"])
            info += f"\n\n- {purchase['fecha']} · S/ {purchase['total_soles']:.2f}: {names}."
        if data["revision_asignacion"]:
            info += "\n\n**Asignación ambigua: requiere revisión del segmento.**"
    else:
        info += "\n\nSin consulta de historiales personales ni asignación de segmento."
    rows = [
        [p["nombre_producto"], p["coleccion"], f"{p['precio_lista']:.2f}"] + ([p["sku"]] if customer_id else [])
        for p in result["productos"]
    ]
    return "", result["historial"], result["estado"], rows, info, trace


def internal_chat_turn(message, history, state, customer_id):
    if not customer_id:
        raise gr.Error("Selecciona una consumidora antes de consultar el historial.")
    return chat_turn(message, history, state, customer_id)


def start_demo_purchase(history, state):
    return chat_turn("Quiero comprar", history, state)


def chat_panel(internal=False):
    if internal:
        gr.Markdown("### Vista interna de demostración\n**Sin autenticación: solo uso local del equipo. No publicar esta vista.** Cambiar de consumidora borra la conversación anterior. Los historiales se consultan únicamente hasta el corte del modelo.")
        customer_id = gr.Dropdown(choices=CHAT.customer_ids(), value=None, label="Consumidora (ID seudónimo)", filterable=True)
    else:
        gr.Markdown("### Conversemos sobre tu cabello\nCuéntame cómo es tu cabello y qué te gustaría mejorar. Encontraremos opciones para ti, paso a paso.\n\n**Demo de compra:** precios y condiciones ilustrativos. Envío S/ 9 a Lima Metropolitana, entrega en 24–48 horas y pago contra entrega. Usaremos datos ficticios; no hay pedidos, envíos ni cobros reales.")
    state = gr.State({})
    with gr.Row():
        with gr.Column(scale=3):
            conversation = gr.Chatbot(
                type="messages", label="Conversación interna" if internal else "Conversación con Amarás",
                height=430, elem_id="chat-interno" if internal else "chat-publico",
                placeholder=(
                    "Selecciona una consumidora y consulta su historial o sus opciones de cuidado."
                    if internal else
                    "¡Hola! Vamos paso a paso. ¿Tu cabello es liso, ondulado, rizado o crespo? "
                    "¿Qué te gustaría mejorar: frizz, resequedad, daño o definición?"
                ),
            )
            message = gr.Textbox(label="Mensaje al asesor interno" if internal else "Tu mensaje", placeholder="¿Qué ha comprado y qué rutina le recomendarías?" if internal else "Tengo cabello rizado y frizz. ¿Qué rutina me recomiendas?", max_lines=4)
            with gr.Row():
                send = gr.Button("Enviar al asesor interno" if internal else "Enviar mensaje", variant="primary")
                clear = gr.Button("Nueva conversación interna" if internal else "Nueva conversación")
            if not internal:
                buy = gr.Button("Preparar mi pedido")
        with gr.Column(scale=2):
            products = gr.Dataframe(
                headers=["Producto", "Colección", "Precio S/"] + (["SKU"] if internal else []), interactive=False,
                label="Productos recuperados del CSV" if internal else "Opciones para tu rutina", wrap=True,
                column_widths=["40%", "22%", "13%", "25%"] if internal else ["50%", "30%", "20%"], max_height=350,
            )
            with gr.Accordion("Trazabilidad técnica del chat", open=internal):
                info = gr.Markdown("Aún no se ha realizado una consulta al LLM.")
                trace = gr.JSON(label="Ejecución LLM y fuentes")
    outputs = [message, conversation, state, products, info, trace]
    inputs = [message, conversation, state]
    if internal:
        inputs.append(customer_id)
        handler = internal_chat_turn
        customer_id.change(reset_chat, outputs=outputs, api_name=False, concurrency_id="chat-llm", concurrency_limit=1)
    else:
        handler = chat_turn
    send.click(handler, inputs, outputs, api_name=False, concurrency_id="chat-llm", concurrency_limit=1)
    message.submit(handler, inputs, outputs, api_name=False, concurrency_id="chat-llm", concurrency_limit=1)
    clear.click(reset_chat, outputs=outputs, api_name=False, concurrency_id="chat-llm", concurrency_limit=1)
    if not internal:
        buy.click(start_demo_purchase, [conversation, state], outputs, api_name=False, concurrency_id="chat-llm", concurrency_limit=1)


with gr.Blocks(title="Amarás | Asesor de rutinas · Grupo 3", css=CSS, head=HEAD, analytics_enabled=False) as demo:
    logo = base64.b64encode((ROOT / "assets/amaras-logo.svg").read_bytes()).decode("ascii")
    gr.HTML(f"""
    <header class="amaras-header">
      <div class="amaras-brand">
        <img class="amaras-logo" src="data:image/svg+xml;base64,{logo}" alt="Amarás" />
        <span class="amaras-label">Cuidado capilar · Una rutina pensada para ti</span>
      </div>
      <div class="amaras-hero">
        <div><h1>Tu pelo tiene su historia.<br/><span>Encontremos tu rutina.</span></h1>
        <p>Cuéntame qué necesita tu pelo. Te acompaño a elegir opciones de Amarás,
        con recomendaciones claras y a tu ritmo.</p></div>
        <svg class="amaras-leaf" viewBox="0 0 120 150" fill="none" stroke="currentColor"
          stroke-width="2" aria-hidden="true">
          <path d="M25 140C30 90 60 60 90 15M48 99C8 95 8 55 15 40C43 44 61 67 48 99ZM66 70C65 28 93 9 111 8C118 38 102 66 66 70ZM32 123C65 100 94 109 106 124C85 147 51 149 32 123Z"/>
        </svg>
      </div>
      <div class="amaras-steps"><span>01 · Te escuchamos</span>
        <span>02 · Elegimos contigo</span><span>03 · Probamos tu pedido</span></div>
      <div class="amaras-credit">Prototipo académico no oficial · Grupo 3 · Sin afiliación comercial con Amarás.</div>
    </header>
    """)
    with gr.Accordion("Panel técnico · equipo", open=False):
        gr.Markdown(f"Segmentación CRM: **{SERVICE.config['modelo']}** · versión `{SERVICE.config['version_modelo']}` · sesión {datetime.now().astimezone().strftime('%d/%m/%Y %H:%M %Z')}")
        configuration = gr.Markdown(gemini_notice())
        demo.load(gemini_notice, outputs=configuration, api_name=False)
        gr.Markdown("**Modo revisión.** RAG local y fichas CSV verificadas. No se envían a Google IDs, historiales, compras, precios internos ni texto libre personal. El cierre de compra es una simulación local sin inventario, pedidos, pagos ni envíos reales.")
    with gr.Tab("Chat con Amarás"):
        chat_panel()
    if INTERNAL_ENABLED:
        with gr.Tab("Chat interno · demo local"):
            chat_panel(internal=True)
    with gr.Tab("Asesor para CRM"):
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 1 · Perfil declarado")
                fields = {}
                for key in ["tipo_cabello", "nivel_dano", "coloracion", "preocupacion_principal"]:
                    fields[key] = gr.Dropdown(choices=SERVICE.config["categoricos"][key], value=DEFAULT[key], label=LABELS[key])
                with gr.Accordion("2 · Historial agregado (hasta 30/09/2025)", open=False):
                    for key in INPUTS[:10]:
                        fields[key] = gr.Number(value=DEFAULT[key], label=LABELS[key])
                channel = gr.Radio(["WhatsApp", "E-commerce"], value="WhatsApp", label="Canal del borrador")
                assign = gr.Button("Asignar segmento y proponer rutina", variant="primary")
            with gr.Column():
                summary = gr.Markdown("### 3 · Recomendación\nCompleta el perfil para consultar el modelo.")
                products = gr.Dataframe(
                    headers=["Rol", "Colección", "Producto", "SKU"], interactive=False,
                    label="Rutina complementaria", wrap=True,
                    column_widths=["23%", "17%", "38%", "22%"],
                )
                with gr.Accordion("Trazabilidad técnica", open=False):
                    output = gr.JSON(label="Respuesta completa")
        assign.click(infer_form, inputs=[fields[key] for key in INPUTS]+[channel], outputs=[summary, products, output], api_name=False)
        api_prediction = gr.JSON(visible=False)
        api_trigger = gr.Button("API de predicción", visible=False)
        api_trigger.click(predict_fields, inputs=[fields[key] for key in INPUTS], outputs=api_prediction, api_name="predecir")
    with gr.Tab("API y redacción local"):
        gr.Markdown("Ejemplo ilustrativo sin identificadores. El LLM local requiere MLX en Apple Silicon; la segmentación y la plantilla funcionan también sin él.")
        if os.environ.get("CODESPACES") == "true":
            gr.Markdown("La redacción local con MLX no está disponible en este entorno Linux. El chat usa Gemini y requiere su propia clave.")
        payload = gr.Textbox(value=json.dumps(DEFAULT, ensure_ascii=False, indent=2), lines=15, label="Variables de entrada (JSON)")
        api_channel = gr.Radio(["WhatsApp", "E-commerce"], value="WhatsApp", label="Canal")
        with gr.Row():
            submit = gr.Button("Consultar API", variant="primary")
            redact = gr.Button("Generar borrador con LLM local", interactive=os.environ.get("CODESPACES") != "true")
        api_output = gr.JSON(label="Respuesta del servicio")
        submit.click(infer_api, [payload, api_channel], api_output, api_name="asesorar")
        redact.click(redact_local, [payload, api_channel], api_output, api_name=False)
    with gr.Tab("Uso responsable"):
        gr.Markdown("### Límites operativos\n- Edad y zona no deciden elegibilidad ni aparecen en el prompt.\n- Revisión de marca y consentimiento antes de cualquier contacto saliente.\n- Sin historial: capturar diagnóstico; no asignar ceros para fabricar un segmento.\n- Datos fuera de rango: rechazar y revisar, no extrapolar silenciosamente.\n- LLM: salida no confiable por defecto; no modifica segmento ni cifras.\n- Registro mínimo: versión, segmento, latencia, fecha y estado, sin entradas personales.\n- El asesor orienta y deriva a canales de venta; no reemplaza checkout, inventario ni pagos.")

if __name__ == "__main__":
    codespaces = os.environ.get("CODESPACES") == "true"
    demo.launch(
        server_name="0.0.0.0" if codespaces else "127.0.0.1",
        server_port=int(os.environ.get("PORT", "7860" if codespaces else "7863")),
        share=False, show_error=True,
    )
