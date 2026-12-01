"""Gráficas (matplotlib) del dashboard."""
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from analisis import ETIQUETAS, predecir, tukey

AZUL, NARANJA, VERDE, MORADO, ROJO, GRIS = "#2563eb", "#f59e0b", "#10b981", "#7c3aed", "#dc2626", "#6b7280"
COLORES_SEG = {
    "Cercanos constantes": VERDE,
    "Comprometidos que invierten": MORADO,
    "Lejanos intermitentes": NARANJA,
    "Cercanos desmotivados": ROJO,
    "Constantes a distancia": AZUL,
}
PALETA_GRUPOS = [AZUL, NARANJA, VERDE, MORADO, ROJO]

plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold",
})


def color_seg(nombre):
    return COLORES_SEG.get(nombre.split(" (")[0], GRIS)


def _etiqueta(c, ancho=12):
    return textwrap.fill(str(c), ancho)


def hist_caja(serie, titulo, factor=1.5):
    s = serie.dropna()
    t = tukey(serie, factor)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 4.6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.hist(s, bins=20, color=AZUL, alpha=0.85, edgecolor="white")
    ax1.axvline(s.mean(), color=ROJO, ls="--", lw=2, label=f"Media {s.mean():.1f}")
    ax1.axvline(s.median(), color=VERDE, ls="-", lw=2, label=f"Mediana {s.median():.1f}")
    ax1.set_ylabel("Atletas")
    ax1.set_title(titulo)
    ax1.legend(frameon=False)
    ax2.boxplot(s, vert=False, whis=factor, patch_artist=True,
                boxprops=dict(facecolor=AZUL, alpha=0.5),
                medianprops=dict(color="black"),
                flierprops=dict(marker="o", markerfacecolor=ROJO, markeredgecolor=ROJO))
    ax2.set_yticks([])
    pad = (s.max() - s.min()) * 0.05 or 1
    ax2.set_xlim(s.min() - pad, s.max() + pad)
    for lim in (t["li"], t["ls"]):
        if s.min() - pad <= lim <= s.max() + pad:
            ax1.axvline(lim, color=GRIS, ls=":", lw=1.5)
    fig.tight_layout()
    return fig


def comparar_grupos(df, valor, grupo, titulo):
    cats = sorted(df[grupo].dropna().unique())
    datos = [df.loc[df[grupo] == c, valor].dropna() for c in cats]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bp = ax.boxplot(datos, patch_artist=True, medianprops=dict(color="black"))
    for i, parche in enumerate(bp["boxes"]):
        parche.set_facecolor(PALETA_GRUPOS[i % len(PALETA_GRUPOS)])
        parche.set_alpha(0.75)
    medias = [d.mean() for d in datos]
    ax.scatter(range(1, len(cats) + 1), medias, marker="D", color="white", edgecolor="black", zorder=5, label="Media")
    ax.set_xticks(range(1, len(cats) + 1))
    ax.set_xticklabels([_etiqueta(c) for c in cats], fontsize=9)
    ax.set_ylabel(ETIQUETAS.get(valor, valor))
    ax.set_title(titulo)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def antes_despues(df_raw, df_limpio, col, titulo):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    datos = [df_raw[col].dropna(), df_limpio[col].dropna()]
    bp = ax.boxplot(datos, patch_artist=True, medianprops=dict(color="black"),
                    flierprops=dict(marker="o", markerfacecolor=ROJO, markeredgecolor=ROJO))
    for parche, color in zip(bp["boxes"], [GRIS, VERDE]):
        parche.set_facecolor(color)
        parche.set_alpha(0.75)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Antes", "Después"])
    ax.set_title(titulo, fontsize=11)
    fig.tight_layout()
    return fig


def ic_diferencia(t):
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    lo, hi = t["ic"]
    ax.hlines(0.5, lo, hi, color=AZUL, lw=5)
    ax.scatter([t["dif"]], [0.5], color=ROJO, s=120, zorder=5)
    ax.axvline(0, color="black", ls="--", lw=1.5)
    ax.text(t["dif"], 0.78, f"Dif. = {t['dif']:.1f}", ha="center", fontsize=10)
    ax.text(lo, 0.2, f"{lo:.1f}", ha="center", fontsize=9)
    ax.text(hi, 0.2, f"{hi:.1f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("Diferencia de asistencia (puntos porcentuales): con − sin equipamiento adecuado")
    ax.set_title("Intervalo de confianza al 95 % de la diferencia (línea punteada = sin diferencia)", fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def grafica_regresion(reg, x_sim=None):
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.scatter(reg["x"], reg["y"], color=AZUL, alpha=0.7, edgecolor="white", s=50, label="Atletas")
    xs = np.linspace(reg["x"].min(), reg["x"].max(), 100)
    ax.plot(xs, predecir(reg, xs), color=ROJO, lw=2.2,
            label=f"y = {reg['intercepto']:.1f} {reg['pendiente']:+.2f}·x  (r = {reg['r']:.2f})")
    if x_sim is not None:
        ax.scatter([x_sim], [predecir(reg, x_sim)], marker="*", s=420, color=NARANJA,
                   edgecolor="black", zorder=6, label="Simulación")
    ax.set_xlabel("Distancia a la cancha (km)")
    ax.set_ylabel("Asistencia (%)")
    ax.set_title("Regresión lineal simple: distancia → asistencia")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def supuestos_regresion(reg):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].scatter(reg["ajustado"], reg["residuos"], color=AZUL, alpha=0.7, edgecolor="white")
    axes[0].axhline(0, color=ROJO, ls="--")
    axes[0].set_xlabel("Valores ajustados")
    axes[0].set_ylabel("Residuos")
    axes[0].set_title("Residuos vs. ajustados", fontsize=11)
    (osm, osr), (pend, inter, _) = stats.probplot(reg["residuos"], dist="norm")
    axes[1].scatter(osm, osr, color=AZUL, alpha=0.7, edgecolor="white")
    axes[1].plot(osm, pend * np.asarray(osm) + inter, color=ROJO, ls="--")
    axes[1].set_xlabel("Cuantiles teóricos")
    axes[1].set_ylabel("Residuos ordenados")
    axes[1].set_title("Gráfico Q-Q de residuos", fontsize=11)
    fig.tight_layout()
    return fig


def silueta_k(df_k, k_opt):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    axes[0].plot(df_k["k"], df_k["Silueta promedio"], marker="o", color=AZUL, lw=2)
    axes[0].axvline(k_opt, color=ROJO, ls="--", label=f"k óptimo = {k_opt}")
    axes[0].set_title("Coeficiente de silueta promedio", fontsize=11)
    axes[0].set_xlabel("Número de segmentos (k)")
    axes[0].set_ylabel("Silueta")
    axes[0].legend(frameon=False)
    axes[1].plot(df_k["k"], df_k["Inercia"], marker="o", color=VERDE, lw=2)
    axes[1].axvline(k_opt, color=ROJO, ls="--")
    axes[1].set_title("Método del codo (apoyo)", fontsize=11)
    axes[1].set_xlabel("Número de segmentos (k)")
    axes[1].set_ylabel("Inercia")
    fig.tight_layout()
    return fig


def dispersion_segmentos(df_seg, centroides):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for nombre in sorted(df_seg["segmento"].unique()):
        sub = df_seg[df_seg["segmento"] == nombre]
        ax.scatter(sub["distancia_km"], sub["asistencia_pct"], s=20 + sub["gasto_mensual_mxn"] / 12,
                   color=color_seg(nombre), alpha=0.75, edgecolor="white", label=nombre)
        c = centroides.loc[nombre]
        ax.scatter(c["distancia_km"], c["asistencia_pct"], marker="*", s=450, color=color_seg(nombre),
                   edgecolor="black", linewidth=1.3, zorder=5)
    ax.scatter([], [], marker="*", s=200, color="white", edgecolor="black", label="Centroide")
    ax.set_xlabel("Distancia a la cancha (km)")
    ax.set_ylabel("Asistencia (%)")
    ax.set_title("Segmentos de atletas (tamaño del punto = gasto mensual)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    return fig


def heatmap_perfil(perfil_norm):
    fig, ax = plt.subplots(figsize=(6, 3.2 + 0.2 * len(perfil_norm)))
    im = ax.imshow(perfil_norm.values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(perfil_norm.shape[1]))
    ax.set_xticklabels(perfil_norm.columns)
    ax.set_yticks(range(perfil_norm.shape[0]))
    ax.set_yticklabels([_etiqueta(i, 22) for i in perfil_norm.index], fontsize=9)
    for i in range(perfil_norm.shape[0]):
        for j in range(perfil_norm.shape[1]):
            v = perfil_norm.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.6 else "black")
    ax.grid(False)
    ax.set_title("Perfil de cada segmento (escala min-max 0–1)")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    return fig


def barras_segmento(perfil, columna, titulo, formato="{:.0f}"):
    fig, ax = plt.subplots(figsize=(6, 3.2 + 0.2 * len(perfil)))
    nombres = list(perfil.index)
    b = ax.barh([_etiqueta(n, 22) for n in nombres], perfil[columna],
                color=[color_seg(n) for n in nombres])
    ax.bar_label(b, labels=[formato.format(v) for v in perfil[columna]], padding=3, fontsize=9)
    ax.invert_yaxis()
    ax.set_title(titulo)
    ax.set_xlim(0, perfil[columna].max() * 1.2)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def barras_grupo(resumen, grupo, titulo):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    b = ax.bar([_etiqueta(g, 12) for g in resumen[grupo]], resumen["Media"],
               color=PALETA_GRUPOS[: len(resumen)])
    ax.bar_label(b, fmt="%.1f", fontsize=9, padding=2)
    ax.set_ylabel("Asistencia promedio (%)")
    ax.set_ylim(0, 100)
    ax.set_title(titulo)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig
