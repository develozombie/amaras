"""Session-only checkout mock: no real contacts, orders, stock or payments."""

import copy
import re
from decimal import Decimal
from uuid import uuid4

import pandas as pd

from rag import normalize

SHIPPING_CENTS = 900
DELIVERY_WINDOW = "24–48 horas"
DISTRICTS = (
    "Ancón", "Ate", "Barranco", "Breña", "Carabayllo", "Chaclacayo", "Chorrillos",
    "Cieneguilla", "Comas", "El Agustino", "Independencia", "Jesús María", "La Molina",
    "La Victoria", "Lima", "Lince", "Los Olivos", "Lurigancho", "Lurín",
    "Magdalena del Mar", "Miraflores", "Pachacámac", "Pucusana", "Pueblo Libre",
    "Puente Piedra", "Punta Hermosa", "Punta Negra", "Rímac", "San Bartolo", "San Borja",
    "San Isidro", "San Juan de Lurigancho", "San Juan de Miraflores", "San Luis",
    "San Martín de Porres", "San Miguel", "Santa Anita", "Santa María del Mar",
    "Santa Rosa", "Santiago de Surco", "Surquillo", "Villa El Salvador",
    "Villa María del Triunfo",
)
DISTRICT_NAMES = {normalize(name): name for name in DISTRICTS}
DISTRICT_NAMES.update({
    "cercado de lima": "Lima", "cercado": "Lima", "surco": "Santiago de Surco",
    "chosica": "Lurigancho", "lurigancho-chosica": "Lurigancho",
})
BUY = r"\b(?:comprar|quiero (?:pedir|la rutina|el shampoo|el acondicionador)|me (?:lo|la|los|las) llevo|hacer (?:mi|el|un) pedido|contra ?entrega|pago al recibir)\b"
CONFIRM = r"(?:si[, ]+)?confirm(?:ar|o)(?: el)? pedido(?: demo)?"
CANCEL = r"(?:cancelar(?: compra| pedido)?|no quiero (?:comprar|seguir))"


def money(cents: int) -> str:
    return f"S/ {cents // 100}.{cents % 100:02d}"


def checkout_turn(message: str, previous: dict, offered_skus: list[str], catalog: pd.DataFrame) -> dict | None:
    text = normalize(message).strip(" .!¿?")
    state = copy.deepcopy(previous)
    cancelled = re.fullmatch(CANCEL, text)
    if not state and (not re.search(BUY, text) or cancelled):
        return None
    records = catalog.set_index("sku").to_dict("index")

    def products() -> list[dict]:
        skus = state.get("skus", state.get("oferta", []))
        if any(sku not in records for sku in skus):
            raise ValueError("Los productos cambiaron. Inicia una nueva conversación para revisar tu pedido de prueba.")
        return [{"sku": sku, **{key: records[sku][key] for key in
                 ("nombre_producto", "coleccion", "tipo_producto", "precio_lista")}} for sku in skus]

    def summary() -> str:
        quantity = state["cantidad"]
        if type(quantity) is not int or quantity < 1:
            raise ValueError("La cantidad del pedido de prueba debe ser un entero positivo.")
        subtotal = 0
        lines = []
        for product in products():
            cents = int((Decimal(str(product["precio_lista"])) * 100).quantize(Decimal("1")))
            subtotal += cents * quantity
            lines.append(f"- {quantity} × **{product['nombre_producto']}** — {money(cents * quantity)}")
        return (
            "**Tu pedido de prueba**\n" + "\n".join(lines)
            + f"\n\nProductos: **{money(subtotal)}** · Envío: **{money(SHIPPING_CENTS)}**"
            + f"\n\n**Total a pagar al recibir: {money(subtotal + SHIPPING_CENTS)}**"
            + f"\n\nEntrega de demostración en **{state['distrito']}**, en {DELIVERY_WINDOW}."
            + "\n\nDatos ficticios: Cliente de demostración · Calle de Ejemplo 123 · 9XX XXX XXX."
        )

    def turn(reply: str) -> dict:
        return {"respuesta": reply, "compra": state, "productos": products()}

    def selection() -> str:
        options = "\n".join(
            f"{i}. **{records[sku]['nombre_producto']}** — S/ {records[sku]['precio_lista']:.2f}"
            for i, sku in enumerate(state["oferta"], 1)
        )
        return "¿Cuáles te gustaría llevar?\n\n" + options + "\n\nDime los números, por ejemplo «1 y 3», o «todos»."

    if cancelled:
        state = {}
        return turn("Listo, cancelé la compra de prueba. Podemos seguir conversando sobre tu rutina.")
    if state.get("paso") == "confirmado":
        if re.fullmatch(CONFIRM, text):
            return turn(f"Tu pedido de prueba **{state['codigo']}** ya está confirmado en esta simulación. No se realizará ningún envío ni cobro.")
        if not re.search(BUY, text):
            return None
        state = {}
    if not state:
        if not offered_skus:
            return turn("Claro, primero encontremos algo para ti. ¿Cómo es tu cabello y qué te gustaría mejorar?")
        if any(sku not in records for sku in offered_skus):
            raise ValueError("La selección de productos ya no está disponible para esta demostración.")
        state = {"paso": "seleccion", "oferta": list(dict.fromkeys(offered_skus))}
        introduction = (
            "¡Vamos a prepararlo! **Esta es una compra de demostración, sin pedido real.** "
            f"El envío cuesta {money(SHIPPING_CENTS)} para Lima Metropolitana y pagarías al recibir.\n\n"
        )
        selected = [sku for sku in state["oferta"]
                    if normalize(records[sku]["tipo_producto"]) in text
                    or normalize(records[sku]["nombre_producto"]) in text]
        if len(selected) == 1:
            state.update(paso="cantidad", skus=selected)
            return turn(introduction + "Elegiste **" + records[selected[0]]["nombre_producto"] + "**. ¿Cuántas unidades quieres?")
        return turn(introduction + selection())
    if text == "cambiar productos":
        state = {"paso": "seleccion", "oferta": state["oferta"]}
        return turn(selection())
    if text == "cambiar cantidad" and state.get("skus"):
        state["paso"] = "cantidad"
        return turn("Claro. ¿Cuántas unidades de cada producto quieres ahora?")
    if text == "cambiar distrito" and state.get("cantidad"):
        state["paso"] = "distrito"
        return turn("Claro. ¿A qué distrito de Lima Metropolitana lo llevaríamos?")
    step = state["paso"]
    if step == "seleccion":
        if text in {"todos", "todo", "la rutina", "rutina completa", "todos los productos"}:
            selected = state["oferta"]
        else:
            numbers = re.findall(r"\b\d+\b", text)
            if numbers:
                indices = list(dict.fromkeys(int(number) for number in numbers))
                if any(index < 1 or index > len(state["oferta"]) for index in indices):
                    return turn("Ese número no está entre las opciones. " + selection())
                selected = [state["oferta"][index-1] for index in indices]
            else:
                selected = [sku for sku in state["oferta"]
                            if normalize(records[sku]["tipo_producto"]) in text
                            or normalize(records[sku]["nombre_producto"]) in text]
            if not selected:
                return turn("No pude identificar cuál elegiste. " + selection())
        state.update(paso="cantidad", skus=selected)
        return turn("Perfecto. ¿Cuántas unidades de cada producto quieres? Puedes decir «una de cada» o una cantidad.")
    if step == "cantidad":
        amount = re.sub(r"^(?:una|uno)\b", "1", text)
        amount = re.sub(r"^dos\b", "2", amount)
        amount = re.sub(r"^tres\b", "3", amount)
        match = re.fullmatch(r"(\d+)(?:\s+(?:de cada(?: uno)?|unidades?(?: de cada(?: uno)?)?))?", amount)
        if not match or int(match[1]) < 1:
            return turn("Dime una cantidad entera mayor que cero, por ejemplo «1 de cada». También puedes escribir «cambiar productos» o «cancelar compra».")
        state.update(paso="distrito", cantidad=int(match[1]))
        return turn("¿A qué distrito de Lima Metropolitana lo llevaríamos? En esta demo cubrimos sus 43 distritos; Callao no está incluido.")
    if step == "distrito":
        district_text = re.sub(r"^(?:estoy en|vivo en|entregar en|en)\s+", "", text)
        district = DISTRICT_NAMES.get(district_text)
        if district is None:
            return turn("Por ahora esta demo solo cubre Lima Metropolitana, sin Callao. Escríbeme el nombre del distrito, por ejemplo «Miraflores» o «San Juan de Lurigancho».")
        state.update(paso="datos_demo", distrito=district)
        return turn(
            f"Para **{district}**, el envío de prueba es {money(SHIPPING_CENTS)} y la entrega sería en {DELIVERY_WINDOW}, "
            "con pago contra entrega, sin adelantos.\n\n"
            "Para cuidarte, no me envíes tu nombre, dirección ni teléfono reales. "
            "¿Continuamos con datos ficticios? Escribe «usar datos de ejemplo»."
        )
    if step == "datos_demo":
        if text not in {"usar datos de ejemplo", "datos de ejemplo", "si", "si por favor"}:
            return turn("Solo usamos datos ficticios en esta demostración. Escribe «usar datos de ejemplo» para revisar el resumen o «cancelar compra».")
        state.update(paso="confirmacion", datos_demo=True)
        return turn(summary() + "\n\n¿Está bien así? Escribe **«confirmar pedido»**, «cambiar productos», «cambiar cantidad», «cambiar distrito» o «cancelar compra».")
    if step == "confirmacion":
        if not re.fullmatch(CONFIRM, text):
            return turn("Aún no lo he confirmado. Para terminar la simulación, escribe «confirmar pedido»; también puedes cambiar productos, cantidad o distrito, o cancelar la compra.")
        if not state.get("datos_demo") or state.get("distrito") not in DISTRICTS:
            raise ValueError("Falta revisar la entrega de demostración antes de confirmar.")
        state.update(paso="confirmado", codigo="DEMO-" + uuid4().hex[:8].upper())
        return turn(
            f"¡Listo! Tu pedido de prueba **{state['codigo']}** quedó confirmado en la simulación.\n\n"
            + summary() + "\n\n**No se ha creado un pedido real y no se realizará ningún envío ni cobro.**"
        )
    raise ValueError("El estado de la compra de prueba no es válido. Inicia una nueva conversación.")
