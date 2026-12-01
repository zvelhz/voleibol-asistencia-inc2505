"""
Genera datos_voleibol.csv: dataset SINTÉTICO y reproducible (semilla fija) para el
trabajo final de INC-2505. Simula a 120 atletas de selecciones juveniles de voleibol
(U15, U17, U19) de una liga municipal, con problemas de calidad diseñados a propósito:
valores faltantes, gastos atípicos y distancias atípicas.

Si se cuenta con datos reales (encuesta/registro de asistencia anonimizado), basta con
reemplazar datos_voleibol.csv conservando los mismos nombres de columna.
"""
import numpy as np
import pandas as pd

SEMILLA = 42
rng = np.random.default_rng(SEMILLA)

SEDES = ["Unidad Deportiva", "Cancha comunitaria A", "Cancha comunitaria B", "Cancha comunitaria C"]
EQUIPAMIENTO = {  # ¿poste fijo con tensores, red en buen estado y balones reglamentarios?
    "Unidad Deportiva": "Sí",
    "Cancha comunitaria A": "Sí",
    "Cancha comunitaria B": "No",
    "Cancha comunitaria C": "No",
}

# Perfiles latentes (NO se guardan en el CSV: K-means debe descubrirlos solo)
# n, asistencia(media, sd), distancia(media, sd), gasto(media, sd), prob. de sede, meses(media, sd)
PERFILES = [
    dict(n=38, asis=(88, 4.5), dist=(2.0, 0.8), gasto=(250, 55), sede_p=[0.50, 0.35, 0.10, 0.05], meses=(20, 8)),
    dict(n=30, asis=(58, 7.0), dist=(9.0, 2.2), gasto=(480, 80), sede_p=[0.05, 0.10, 0.45, 0.40], meses=(10, 5)),
    dict(n=26, asis=(62, 7.0), dist=(2.5, 1.0), gasto=(210, 50), sede_p=[0.40, 0.10, 0.25, 0.25], meses=(9, 5)),
    dict(n=26, asis=(91, 3.5), dist=(4.0, 1.1), gasto=(700, 90), sede_p=[0.40, 0.45, 0.10, 0.05], meses=(28, 9)),
]

filas = []
for p in PERFILES:
    n = p["n"]
    filas.append(pd.DataFrame({
        "asistencia_pct": rng.normal(*p["asis"], n),
        "distancia_km": rng.normal(*p["dist"], n),
        "gasto_mensual_mxn": rng.normal(*p["gasto"], n),
        "meses_en_equipo": rng.normal(*p["meses"], n),
        "sede": rng.choice(SEDES, size=n, p=p["sede_p"]),
    }))
df = pd.concat(filas, ignore_index=True)

df["asistencia_pct"] = df["asistencia_pct"].clip(20, 100).round(1)
df["distancia_km"] = df["distancia_km"].clip(lower=0.3).round(1)
df["gasto_mensual_mxn"] = df["gasto_mensual_mxn"].clip(lower=80).round(0)
df["meses_en_equipo"] = df["meses_en_equipo"].clip(lower=1).round(0).astype(int)

df["categoria"] = rng.choice(["U15", "U17", "U19"], size=len(df), p=[0.35, 0.35, 0.30])
rangos_edad = {"U15": (12, 14), "U17": (15, 16), "U19": (17, 18)}
df["edad"] = [int(rng.integers(rangos_edad[c][0], rangos_edad[c][1] + 1)) for c in df["categoria"]]
df["equipamiento_adecuado"] = df["sede"].map(EQUIPAMIENTO)

# Mezclar filas para que no quede rastro del orden de generación
df = df.sample(frac=1, random_state=SEMILLA).reset_index(drop=True)

# ---- Problemas de calidad diseñados con intención propia ----
idx = rng.permutation(len(df))
idx_gasto_atipico = idx[:3]          # gasto extremo (p. ej. pago de uniforme + viaje a torneo)
idx_dist_atipica = idx[3:5]          # viven en otro municipio
idx_falta_asistencia = idx[5:14]     # asistencia no registrada (9 casos)
idx_falta_gasto = idx[14:21]         # gasto no reportado en la encuesta (7 casos)

df.loc[idx_gasto_atipico, "gasto_mensual_mxn"] = [2850, 3200, 2600]
df.loc[idx_dist_atipica, "distancia_km"] = [31.0, 27.5]
df.loc[idx_falta_asistencia, "asistencia_pct"] = np.nan
df.loc[idx_falta_gasto, "gasto_mensual_mxn"] = np.nan

df.insert(0, "id_atleta", [f"A{i + 1:03d}" for i in range(len(df))])

# Datos personales FICTICIOS (nombre y teléfono del tutor). Se generan con su propia semilla,
# así que no alteran ningún valor de las demás columnas. La app solo los muestra enmascarados.
from seguridad import generar_datos_personales
df = df.merge(generar_datos_personales(df["id_atleta"]), on="id_atleta")

df = df[["id_atleta", "nombre_completo", "telefono_tutor", "categoria", "edad", "sede",
         "equipamiento_adecuado", "distancia_km", "gasto_mensual_mxn", "meses_en_equipo", "asistencia_pct"]]

df.to_csv("datos_voleibol.csv", index=False)
print(f"datos_voleibol.csv generado: {df.shape[0]} filas x {df.shape[1]} columnas")
print(df.isna().sum().to_string())
