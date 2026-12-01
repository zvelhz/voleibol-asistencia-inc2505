"""
Seguridad: enmascaramiento de datos personales (data masking).
Regla: de cada palabra del nombre se conservan la primera y la última letra
y todo lo del medio se sustituye por asteriscos.
    "Jose Manuel Flores Vega" -> "J**e M****l F****s V**a"
El proyecto NO guarda nombres reales: aquí se usan nombres ficticios solo para demostrar la técnica.
"""
import numpy as np
import pandas as pd

NOMBRES = ["Jose Manuel", "Maria Fernanda", "Luis Angel", "Ana Sofia", "Carlos", "Diego", "Valeria",
           "Miguel Angel", "Paola", "Ricardo", "Daniela", "Emiliano", "Camila", "Jorge", "Regina",
           "Hector", "Ximena", "Ivan", "Alejandro", "Fernanda"]
APELLIDOS = ["Flores", "Vega", "Ruiz", "Garcia", "Gomez", "Sanchez", "Navarro", "Torres", "Ramirez",
             "Hernandez", "Morales", "Castillo", "Ortega", "Mendoza", "de la Cruz", "Reyes", "Salgado", "Cortes"]


def enmascarar_palabra(palabra):
    if len(palabra) <= 2:
        return palabra[:1] + "*" * (len(palabra) - 1)
    return palabra[0] + "*" * (len(palabra) - 2) + palabra[-1]


def enmascarar_nombre(nombre):
    if nombre is None or (isinstance(nombre, float) and np.isnan(nombre)):
        return None
    return " ".join(enmascarar_palabra(p) for p in str(nombre).split())


def enmascarar_telefono(telefono):
    """Oculta todo salvo los últimos 4 dígitos."""
    if telefono is None or (isinstance(telefono, float) and np.isnan(telefono)):
        return None
    t = str(telefono)
    if len(t) <= 4:
        return "*" * len(t)
    return "*" * (len(t) - 4) + t[-4:]


def generar_datos_personales(ids, semilla=7):
    """Tabla FICTICIA de datos personales (el primer registro es el ejemplo del profesor)."""
    rng = np.random.default_rng(semilla)
    filas = []
    for i, id_atleta in enumerate(ids):
        if i == 0:
            nombre = "Jose Manuel Flores Vega"
        else:
            nombre = f"{rng.choice(NOMBRES)} {rng.choice(APELLIDOS)} {rng.choice(APELLIDOS)}"
        telefono = "000" + "".join(str(d) for d in rng.integers(0, 10, 7))  # prefijo 000: no corresponde a un número real
        filas.append((id_atleta, nombre, telefono))
    return pd.DataFrame(filas, columns=["id_atleta", "nombre_completo", "telefono_tutor"])
