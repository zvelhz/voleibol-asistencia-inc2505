"""
Lógica de análisis del trabajo final INC-2505 (sin interfaz).
U2 descriptiva · U3 limpieza · U4 inferencia · U5 K-means.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

SEMILLA = 42
RUTA_DATOS = Path(__file__).parent / "datos_voleibol.csv"

COLS_NUM = ["asistencia_pct", "distancia_km", "gasto_mensual_mxn", "meses_en_equipo"]
FEATURES = ["asistencia_pct", "distancia_km", "gasto_mensual_mxn"]
ETIQUETAS = {
    "asistencia_pct": "Asistencia (%)",
    "distancia_km": "Distancia a la cancha (km)",
    "gasto_mensual_mxn": "Gasto mensual (MXN)",
    "meses_en_equipo": "Meses en el equipo",
}


def cargar_datos():
    return pd.read_csv(RUTA_DATOS, dtype={"telefono_tutor": str})


# ---------------------------------------------------------------- U2
def descriptivas(df, cols=COLS_NUM):
    filas = []
    for c in cols:
        s = df[c].dropna()
        filas.append({
            "Variable": ETIQUETAS[c],
            "n": int(s.size),
            "Faltantes": int(df[c].isna().sum()),
            "Media": s.mean(),
            "Mediana": s.median(),
            "Desv. estándar": s.std(ddof=1),
            "Mínimo": s.min(),
            "Máximo": s.max(),
            "Rango": s.max() - s.min(),
        })
    return pd.DataFrame(filas).round(2)


def tukey(serie, factor=1.5):
    """Regla de Tukey: atípico si está fuera de [Q1 - f*IQR, Q3 + f*IQR]."""
    s = serie.dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    li, ls = q1 - factor * iqr, q3 + factor * iqr
    mask = (serie < li) | (serie > ls)  # NaN -> False
    return {"q1": float(q1), "q3": float(q3), "iqr": float(iqr),
            "li": float(li), "ls": float(ls), "mask": mask, "n_atipicos": int(mask.sum())}


def resumen_por_grupo(df, valor, grupo):
    out = df.groupby(grupo)[valor].agg(["count", "mean", "median", "std"]).round(2)
    out.columns = ["n", "Media", "Mediana", "Desv. estándar"]
    return out.reset_index()


# ---------------------------------------------------------------- U3
def limpiar(df, factor=1.5):
    """
    1) Imputación por mediana (asistencia y gasto con faltantes)
    2) Capping / winsorización con los límites de Tukey (gasto y distancia)
    Devuelve (df_limpio, info). La estandarización z-score y el min-max se aplican
    más adelante, sobre los datos ya limpios.
    """
    out = df.copy()
    info = {"imputados": {}, "mediana": {}, "capping": {}}

    for c in ["asistencia_pct", "gasto_mensual_mxn"]:
        med = float(out[c].median())
        info["imputados"][c] = int(out[c].isna().sum())
        info["mediana"][c] = med
        out[c] = out[c].fillna(med)

    for c in ["gasto_mensual_mxn", "distancia_km"]:
        t = tukey(out[c], factor)
        info["capping"][c] = {"li": t["li"], "ls": t["ls"], "n": t["n_atipicos"]}
        out[c] = out[c].clip(lower=t["li"], upper=t["ls"])

    return out, info


def efecto_limpieza(df_raw, df_limpio, k):
    """Compara resultados ANTES (casos completos, sin tratar atípicos) y DESPUÉS de limpiar."""
    filas = []
    for c in ["distancia_km", "gasto_mensual_mxn"]:
        for nombre, d in [("Antes", df_raw), ("Después", df_limpio)]:
            s = d[c].dropna()
            filas.append({"Variable": ETIQUETAS[c], "Etapa": nombre, "n": int(s.size),
                          "Media": s.mean(), "Desv. estándar": s.std(ddof=1), "Máximo": s.max()})
    tabla_stats = pd.DataFrame(filas).round(2)

    reg_a, reg_d = regresion(df_raw), regresion(df_limpio)
    t_a, t_d = prueba_t(df_raw), prueba_t(df_limpio)

    def silueta(d):
        c = d[FEATURES].dropna()
        Xe = StandardScaler().fit_transform(c.values)
        et = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit_predict(Xe)
        return float(silhouette_score(Xe, et)), len(c)

    s_a, n_a = silueta(df_raw)
    s_d, n_d = silueta(df_limpio)

    comparacion = pd.DataFrame([
        {"Resultado": "Atletas usados en K-means", "Antes": n_a, "Después": n_d},
        {"Resultado": "Pearson r (distancia vs. asistencia)", "Antes": round(reg_a["r"], 3), "Después": round(reg_d["r"], 3)},
        {"Resultado": "Pendiente (pts de asistencia por km)", "Antes": round(reg_a["pendiente"], 3), "Después": round(reg_d["pendiente"], 3)},
        {"Resultado": "Diferencia de medias, con vs. sin equipamiento (pts)", "Antes": round(t_a["dif"], 2), "Después": round(t_d["dif"], 2)},
        {"Resultado": "Valor p de la prueba t", "Antes": f"{t_a['p']:.2e}", "Después": f"{t_d['p']:.2e}"},
        {"Resultado": f"Silueta de K-means (k = {k})", "Antes": round(s_a, 3), "Después": round(s_d, 3)},
    ])
    return tabla_stats, comparacion


def escalar_zscore(df, cols=FEATURES):
    esc = StandardScaler()
    return esc.fit_transform(df[cols].values), esc


def escalar_minmax(df, cols=FEATURES):
    esc = MinMaxScaler()
    return esc.fit_transform(df[cols].values), esc


# ---------------------------------------------------------------- U4
def prueba_t(df, valor="asistencia_pct", grupo="equipamiento_adecuado", niveles=("Sí", "No")):
    """t de Student (varianzas iguales) con IC 95 % de la diferencia de medias."""
    a = df.loc[df[grupo] == niveles[0], valor].dropna()
    b = df.loc[df[grupo] == niveles[1], valor].dropna()
    na, nb = len(a), len(b)
    gl = na + nb - 2
    t, p = stats.ttest_ind(a, b, equal_var=True)
    sp2 = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / gl
    se = np.sqrt(sp2 * (1 / na + 1 / nb))
    dif = a.mean() - b.mean()
    tcrit = stats.t.ppf(0.975, gl)
    d_cohen = dif / np.sqrt(sp2)
    welch = stats.ttest_ind(a, b, equal_var=False)
    mw = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "niveles": niveles, "n": (na, nb), "medias": (float(a.mean()), float(b.mean())),
        "desv": (float(a.std(ddof=1)), float(b.std(ddof=1))),
        "dif": float(dif), "se": float(se), "t": float(t), "p": float(p), "gl": int(gl),
        "ic": (float(dif - tcrit * se), float(dif + tcrit * se)), "d": float(d_cohen),
        "shapiro_p": (float(stats.shapiro(a).pvalue), float(stats.shapiro(b).pvalue)),
        "levene_p": float(stats.levene(a, b, center="median").pvalue),
        "welch_p": float(welch.pvalue),
        "mannwhitney_p": float(mw.pvalue),
    }


def regresion(df, x="distancia_km", y="asistencia_pct"):
    d = df[[x, y]].dropna()
    res = stats.linregress(d[x], d[y])
    n = len(d)
    tcrit = stats.t.ppf(0.975, n - 2)
    ajustado = res.intercept + res.slope * d[x]
    resid = d[y] - ajustado
    rho_het = stats.spearmanr(np.abs(resid), ajustado)
    spearman = stats.spearmanr(d[x], d[y])
    return {
        "n": n, "pendiente": float(res.slope), "intercepto": float(res.intercept),
        "r": float(res.rvalue), "r2": float(res.rvalue ** 2), "p": float(res.pvalue),
        "ic_pendiente": (float(res.slope - tcrit * res.stderr), float(res.slope + tcrit * res.stderr)),
        "shapiro_resid_p": float(stats.shapiro(resid).pvalue),
        "heterocedasticidad_p": float(rho_het.pvalue),
        "spearman": float(spearman.correlation),
        "x": d[x].values, "y": d[y].values, "ajustado": ajustado.values, "residuos": resid.values,
    }


def predecir(reg, x):
    return reg["intercepto"] + reg["pendiente"] * x


# ---------------------------------------------------------------- U5
ACCIONES = {
    "Cercanos constantes": "Reconocerlos y darles rol de capitanes o mentores con las categorías menores; mantener sus horarios estables.",
    "Constantes a distancia": "Asegurar su traslado (transporte compartido) para que la distancia no termine por alejarlos.",
    "Comprometidos que invierten": "Invitarlos a ser embajadores del crowdfunding transparente y la trazabilidad de insumos; vigilar que su gasto no se vuelva una carga (becas parciales).",
    "Lejanos intermitentes": "Transporte compartido, horarios flexibles y sesiones en la cancha comunitaria más cercana; seguimiento al llegar a 2 faltas consecutivas.",
    "Cercanos desmotivados": "Atender causas no logísticas: saturación de horarios, equipamiento y motivación; entrevistas breves, mini-torneos internos y rotación de roles.",
}


def nombrar_segmentos(centros_z):
    """Nombre por regla a partir de los centroides estandarizados (asistencia, distancia, gasto)."""
    nombres = []
    for a, d, g in centros_z:
        if a > 0:
            if g > 0.5:
                n = "Comprometidos que invierten"
            elif d <= 0:
                n = "Cercanos constantes"
            else:
                n = "Constantes a distancia"
        else:
            n = "Lejanos intermitentes" if d > 0 else "Cercanos desmotivados"
        nombres.append(n)
    # Si K-means encuentra más de un segmento con el mismo nombre, se numeran
    repetidos = {n for n in nombres if nombres.count(n) > 1}
    contador = {}
    final = []
    for n in nombres:
        if n in repetidos:
            contador[n] = contador.get(n, 0) + 1
            final.append(f"{n} ({contador[n]})")
        else:
            final.append(n)
    return final


def accion_de(nombre):
    return ACCIONES.get(nombre.split(" (")[0], "Definir una acción específica a partir del perfil del segmento.")


def segmentar(df_limpio, k_min=2, k_max=8):
    Xe, esc = escalar_zscore(df_limpio)
    filas = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA)
        et = km.fit_predict(Xe)
        filas.append({"k": k, "Silueta promedio": silhouette_score(Xe, et), "Inercia": km.inertia_})
    df_k = pd.DataFrame(filas)
    k_opt = int(df_k.loc[df_k["Silueta promedio"].idxmax(), "k"])

    modelo = KMeans(n_clusters=k_opt, n_init=10, random_state=SEMILLA).fit(Xe)
    nombres = nombrar_segmentos(modelo.cluster_centers_)
    mapa = dict(enumerate(nombres))

    df_seg = df_limpio.copy()
    df_seg["cluster"] = modelo.labels_
    df_seg["segmento"] = df_seg["cluster"].map(mapa)
    df_seg["silueta_i"] = silhouette_samples(Xe, modelo.labels_)

    perfil = df_seg.groupby("segmento").agg(
        Atletas=("id_atleta", "count"),
        Asistencia=("asistencia_pct", "mean"),
        Distancia=("distancia_km", "mean"),
        Gasto=("gasto_mensual_mxn", "mean"),
    )
    perfil["% de atletas"] = 100 * perfil["Atletas"] / perfil["Atletas"].sum()
    perfil["Acción propuesta"] = [accion_de(n) for n in perfil.index]
    perfil = perfil.sort_values("Asistencia", ascending=False)

    # Perfil normalizado 0-1 (min-max) para comparar variables en distintas unidades
    mm = MinMaxScaler().fit(df_limpio[FEATURES].values)
    perfil_norm = pd.DataFrame(
        mm.transform(perfil[["Asistencia", "Distancia", "Gasto"]].values),
        index=perfil.index, columns=["Asistencia", "Distancia", "Gasto"])

    centroides = esc.inverse_transform(modelo.cluster_centers_)
    centroides = pd.DataFrame(centroides, columns=FEATURES, index=nombres)

    return {"df_k": df_k, "k_opt": k_opt, "df_seg": df_seg, "perfil": perfil,
            "perfil_norm": perfil_norm, "centroides": centroides,
            "silueta_global": float(silhouette_score(Xe, modelo.labels_))}
