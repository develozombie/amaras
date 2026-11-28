"""Validaciones de entrada para la exportación de despliegue de Amarás."""

import numpy as np


def validar_enteros(frame):
    for column in ("recencia_dias", "frecuencia_compras", "sesiones"):
        values = frame[column]
        if not np.isfinite(values).all() or not (values % 1 == 0).all():
            raise ValueError(f"{column} requiere un número entero finito.")
    return frame
