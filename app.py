"""
Dashboard final · INC-2505 Análisis y Exploración de Datos
Asistencia y deserción en el voleibol juvenil de Cuautla.
Autor: Gael Martínez Alanís
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import analisis as an
import graficos as gr
import seguridad as sg

# Cambia a False cuando reemplaces datos_voleibol.csv con datos reales (ver README.md)
DATOS_SIMULADOS = True

st.set_page_config(page_title="Asistencia en voleibol juvenil · Cuautla", page_icon="🏐", layout="wide")


@st.cache_data
def preparar():
    df = an.cargar_datos()
    dl, info = an.limpiar(df)
    seg = an.segmentar(dl)
    tabla_stats, comparacion = an.efecto_limpieza(df, dl, seg["k_opt"])
    return df, dl, info, seg, tabla_stats, comparacion


def mostrar(fig):
    st.pyplot(fig)
    plt.close(fig)


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


df, dl, info, seg, tabla_stats, comparacion = preparar()
t = an.prueba_t(dl)
reg = an.regresion(dl)
perfil = seg["perfil"]
k_opt = seg["k_opt"]

# ------------------------------------------------------------------ Encabezado
st.title("🏐 ¿Por qué faltan los atletas? Asistencia en el voleibol juvenil de Cuautla")
st.caption("INC-2505 · Análisis y Exploración de Datos · Trabajo final · Autor: Gael Martínez Alanís")
st.markdown(
    "**Pregunta de decisión:** con un presupuesto limitado, ¿qué factores se asocian a la baja asistencia "
    "(antesala de la deserción) y qué acción distinta conviene aplicar a cada tipo de atleta?"
)
if DATOS_SIMULADOS:
    st.warning("Dataset **sintético** diseñado para este ejercicio (semilla fija). Ver la sección 'Situación y datos'.")

# ------------------------------------------------------------------ Barra lateral (filtros)
st.sidebar.header("Filtros de exploración")
sel_cat = st.sidebar.multiselect("Categoría", sorted(df["categoria"].unique()), default=sorted(df["categoria"].unique()))
sel_sede = st.sidebar.multiselect("Sede", sorted(df["sede"].unique()), default=sorted(df["sede"].unique()))
df_f = df[df["categoria"].isin(sel_cat) & df["sede"].isin(sel_sede)]
st.sidebar.metric("Atletas con el filtro", len(df_f))
st.sidebar.caption("Los filtros se aplican a la pestaña **Exploración**. Los modelos (limpieza, inferencia y K-means) usan siempre a los 120 atletas.")

tabs = st.tabs([
    "📌 Situación y datos", "📊 Exploración", "🧹 Limpieza",
    "🔬 Inferencia", "🧩 Segmentos", "🏁 Conclusión", "🔒 Seguridad",
])

# ================================================================== U1
with tabs[0]:
    st.header("Situación y datos")
    st.subheader("La situación")
    st.markdown(
        "En las selecciones juveniles de voleibol (U15, U17 y U19) de una liga municipal de Cuautla, Morelos, "
        "hay atletas que dejan de asistir a los entrenamientos y terminan abandonando el deporte. "
        "Las causas posibles son logísticas (distancia a la cancha), económicas (gasto mensual en traslado, "
        "cuotas e insumos) y de infraestructura (postes fijos con tensores, redes y balones reglamentarios). "
        "Los recursos del club son limitados y **no se puede dar el mismo apoyo a todos**."
    )
    st.subheader("Fuente y descripción del dataset")
    if DATOS_SIMULADOS:
        st.markdown(
            f"**Fuente:** dataset sintético y reproducible (`generar_datos.py`, semilla 42) con **{len(df)} atletas**, "
            "inspirado en el contexto del proyecto VoleiCuautla. Se diseñó con problemas de calidad intencionales: "
            "valores faltantes, gastos atípicos y distancias atípicas."
        )
    else:
        st.markdown(
            f"**Fuente:** registro de asistencia de los entrenadores y encuesta breve a atletas y tutores. "
            f"**{len(df)} atletas** de la liga."
        )
    diccionario = pd.DataFrame([
        ["id_atleta", "Cualitativa nominal", "Código anónimo del atleta (A001…)"],
        ["categoria", "Cualitativa ordinal", "U15, U17 o U19"],
        ["edad", "Cuantitativa discreta", "Edad en años (12 a 18)"],
        ["sede", "Cualitativa nominal", "Unidad Deportiva o cancha comunitaria A, B, C donde entrena"],
        ["equipamiento_adecuado", "Cualitativa nominal (dicotómica)", "Sí/No: poste fijo con tensores, red en buen estado y balones reglamentarios"],
        ["distancia_km", "Cuantitativa continua (razón)", "Distancia aproximada de su casa a la cancha"],
        ["gasto_mensual_mxn", "Cuantitativa continua (razón)", "Gasto mensual del atleta en traslado, cuotas e insumos (MXN)"],
        ["meses_en_equipo", "Cuantitativa discreta (razón)", "Antigüedad en el equipo"],
        ["asistencia_pct", "Cuantitativa continua (razón)", "% de entrenamientos asistidos en el último mes"],
    ], columns=["Variable", "Tipo de dato", "Descripción"])
    st.dataframe(diccionario)

    st.subheader("Consideración ética y privacidad")
    st.markdown(
        "Se trabaja con **menores de edad (12 a 18 años)**, por lo que el riesgo principal es la reidentificación y "
        "el uso indebido de sus datos. Protocolo de manejo ético:\n"
        "- **Consentimiento informado** de madres, padres o tutores y **asentimiento** del atleta.\n"
        "- **Minimización:** no se recolectan nombres, CURP, domicilio, teléfono ni fotografías; la distancia se registra en km aproximados, no como dirección.\n"
        "- **Anonimización:** cada atleta se identifica solo con un código (A001…).\n"
        "- **Agregación:** el dashboard se centra en resultados por grupo y segmento; las únicas filas individuales visibles llevan solo el código anónimo, sin datos personales.\n"
        "- **Uso acotado:** los resultados sirven para decidir apoyos al grupo, **no** para sancionar ni excluir atletas.\n"
        "- **Resguardo:** el archivo original se conserva solo con el responsable del estudio."
    )
    st.subheader("¿Por qué este dataset sirve para la pregunta?")
    st.markdown(
        "Contiene el resultado que interesa (**asistencia**) y tres posibles factores que el club sí puede intervenir o "
        "atender: **distancia**, **gasto** y **equipamiento de la sede**. Además incluye categoría, sede y antigüedad para "
        "comparar subgrupos. Con estas variables se puede contrastar una diferencia entre sedes, medir una relación "
        "(distancia–asistencia) y agrupar a los atletas en perfiles que reciban acciones distintas."
    )
    st.subheader("Vista previa")
    st.dataframe(df.head(10))

# ================================================================== U2
with tabs[1]:
    st.header("Estadística descriptiva y exploratoria")
    if len(df_f) == 0:
        st.warning("Con los filtros elegidos no hay atletas. Selecciona al menos una categoría y una sede.")
    else:
        st.markdown(f"Mostrando **{len(df_f)}** atletas según los filtros de la barra lateral.")
        st.dataframe(an.descriptivas(df_f))

        c1, c2 = st.columns([1, 1])
        with c1:
            var = st.selectbox("Variable a explorar", an.COLS_NUM, format_func=lambda c: an.ETIQUETAS[c])
        with c2:
            factor = st.slider("Factor de la regla de Tukey (1.5 = estándar)", 1.0, 3.0, 1.5, 0.5)

        serie = df_f[var]
        tk = an.tukey(serie, factor)
        s = serie.dropna()
        col_g, col_t = st.columns([3, 2])
        with col_g:
            mostrar(gr.hist_caja(serie, f"Distribución de {an.ETIQUETAS[var]}", factor))
        with col_t:
            st.markdown("**Regla de Tukey (IQR)**")
            st.markdown(
                f"- Q1 = {tk['q1']:.1f} · Q3 = {tk['q3']:.1f} · IQR = {tk['iqr']:.1f}\n"
                f"- Límites: [{tk['li']:.1f}, {tk['ls']:.1f}]\n"
                f"- Atípicos detectados: **{tk['n_atipicos']}**"
            )
            if tk["n_atipicos"] > 0:
                st.dataframe(df_f.loc[tk["mask"], ["id_atleta", "sede", var]].sort_values(var, ascending=False))

        st.subheader("Interpretación")
        sesgo = ""
        if s.mean() > s.median() * 1.1:
            sesgo = "La media es mayor que la mediana: la distribución tiene **sesgo a la derecha** y unos pocos valores altos jalan el promedio."
        elif s.mean() < s.median() * 0.9:
            sesgo = "La media es menor que la mediana: la distribución tiene **sesgo a la izquierda** y unos pocos valores bajos jalan el promedio."
        else:
            sesgo = "La media y la mediana son parecidas: la distribución es relativamente simétrica."
        contexto = {
            "asistencia_pct": "Una asistencia baja es la señal de alerta de deserción; si la mediana supera claramente a la media, existe un grupo con asistencia mucho menor que el resto.",
            "distancia_km": "Los valores atípicos suelen ser atletas que viven en otras localidades o municipios. No son errores: son justo quienes enfrentan la mayor barrera para llegar.",
            "gasto_mensual_mxn": "Los gastos extremos suelen corresponder a pagos únicos (uniformes, inscripciones, viajes a torneo) y conviene separarlos de la cuota mensual normal.",
            "meses_en_equipo": "Los atletas con mucha antigüedad son el núcleo estable del equipo y pueden ser referentes para los nuevos.",
        }[var]
        st.markdown(
            f"- Media **{s.mean():.1f}**, mediana **{s.median():.1f}**, desviación estándar **{s.std(ddof=1):.1f}**, rango **{s.max() - s.min():.1f}**.\n"
            f"- {sesgo}\n- {contexto}"
        )

        st.subheader("Comparación entre subgrupos")
        grupo = st.radio("Comparar la asistencia por:", ["sede", "categoria", "equipamiento_adecuado"], horizontal=True,
                         format_func=lambda g: {"sede": "Sede", "categoria": "Categoría", "equipamiento_adecuado": "Equipamiento adecuado"}[g])
        resumen = an.resumen_por_grupo(df_f, "asistencia_pct", grupo)
        cg1, cg2 = st.columns([3, 2])
        with cg1:
            mostrar(gr.comparar_grupos(df_f, "asistencia_pct", grupo, f"Asistencia por {grupo}"))
        with cg2:
            st.dataframe(resumen)
        if len(resumen) >= 2:
            alto = resumen.loc[resumen["Media"].idxmax()]
            bajo = resumen.loc[resumen["Media"].idxmin()]
            st.success(
                f"**Lectura accionable:** el grupo con menor asistencia promedio es **{bajo[grupo]}** ({bajo['Media']:.1f} %), "
                f"{alto['Media'] - bajo['Media']:.1f} puntos por debajo de **{alto[grupo]}** ({alto['Media']:.1f} %). "
                "Ahí conviene concentrar la revisión de causas y de apoyos."
            )

# ================================================================== U3
with tabs[2]:
    st.header("Preparación y limpieza de datos")
    faltantes = df[["asistencia_pct", "gasto_mensual_mxn"]].isna().sum()
    st.markdown(
        f"**Problemas de calidad detectados:** {int(faltantes['asistencia_pct'])} atletas sin asistencia registrada, "
        f"{int(faltantes['gasto_mensual_mxn'])} sin gasto reportado, "
        f"{info['capping']['gasto_mensual_mxn']['n']} gastos atípicos y {info['capping']['distancia_km']['n']} distancias atípicas (regla de Tukey)."
    )
    st.subheader("Técnicas aplicadas y por qué")
    cm, cd = info["capping"]["gasto_mensual_mxn"], info["capping"]["distancia_km"]
    just = pd.DataFrame([
        ["Imputación por mediana", "Asistencia y gasto",
         f"La mediana no se deja arrastrar por los extremos (la media de gasto está inflada por unos pocos pagos altos). "
         f"Se usó {info['mediana']['asistencia_pct']:.1f} % para asistencia y ${info['mediana']['gasto_mensual_mxn']:,.0f} para gasto. "
         "Eliminar las filas habría perdido atletas valiosos para el análisis."],
        ["Capping (winsorización) con límites de Tukey", "Gasto y distancia",
         f"Se conservan los atletas atípicos (son reales y relevantes) pero se limita su influencia: gasto máx. ${cm['ls']:,.0f} y distancia máx. {cd['ls']:.1f} km. "
         "Borrarlos eliminaría justamente al grupo con más riesgo de abandono."],
        ["Estandarización z-score", "Asistencia, distancia y gasto (para K-means)",
         "K-means usa distancias euclidianas: sin escalar, el gasto (cientos de pesos) dominaría sobre los kilómetros y el porcentaje. "
         "Se prefiere al min-max porque este último depende de los extremos."],
        ["Escalado min-max (0–1)", "Perfil de segmentos",
         "Solo para comparar visualmente los perfiles de los segmentos en un mapa de calor con una escala común e interpretable."],
    ], columns=["Técnica", "Variables", "Por qué esta y no otra"])
    st.dataframe(just)

    st.subheader("Antes y después de limpiar")
    b1, b2 = st.columns(2)
    with b1:
        mostrar(gr.antes_despues(df, dl, "distancia_km", "Distancia (km)"))
    with b2:
        mostrar(gr.antes_despues(df, dl, "gasto_mensual_mxn", "Gasto mensual (MXN)"))
    st.dataframe(tabla_stats)
    st.markdown("**Efecto de la limpieza en los resultados de los análisis:**")
    st.dataframe(comparacion)
    reg_a = an.regresion(df)
    if abs(reg["r"]) > abs(reg_a["r"]):
        st.info(
            f"Al limitar las distancias extremas, la relación distancia–asistencia se ve más clara: "
            f"r pasó de {reg_a['r']:.2f} a {reg['r']:.2f} y la pendiente de {reg_a['pendiente']:.2f} a {reg['pendiente']:.2f} puntos por km."
        )
    else:
        st.info(
            f"La limpieza modificó la relación distancia–asistencia: r pasó de {reg_a['r']:.2f} a {reg['r']:.2f} "
            f"y la pendiente de {reg_a['pendiente']:.2f} a {reg['pendiente']:.2f} puntos por km."
        )
    Xz, _ = an.escalar_zscore(dl)
    st.caption(
        f"Verificación del z-score: media ≈ {Xz.mean(axis=0).round(2).tolist()} y desviación estándar ≈ {Xz.std(axis=0).round(2).tolist()} "
        "(asistencia, distancia, gasto)."
    )

# ================================================================== U4
with tabs[3]:
    st.header("Análisis inferencial")
    st.caption("Se usan los datos ya limpios (120 atletas). α = 0.05.")

    st.subheader("A. Prueba t de Student: ¿importa el equipamiento de la sede?")
    st.markdown(
        "- **H₀:** la asistencia promedio es igual en sedes con y sin equipamiento adecuado (μ_con = μ_sin).\n"
        "- **H₁:** la asistencia promedio es distinta (μ_con ≠ μ_sin)."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Asistencia con equipamiento", f"{t['medias'][0]:.1f} %", f"n = {t['n'][0]}", delta_color="off")
    m2.metric("Asistencia sin equipamiento", f"{t['medias'][1]:.1f} %", f"n = {t['n'][1]}", delta_color="off")
    m3.metric("Diferencia", f"{t['dif']:.1f} pts")
    m4.metric("Valor p", fmt_p(t["p"]))
    st.markdown(
        f"t({t['gl']}) = {t['t']:.2f}, p {('< 0.001' if t['p'] < 0.001 else '= ' + fmt_p(t['p']))}, "
        f"IC 95 % de la diferencia = [{t['ic'][0]:.1f}, {t['ic'][1]:.1f}] puntos, d de Cohen = {t['d']:.2f}."
    )
    ca, cb = st.columns(2)
    with ca:
        mostrar(gr.comparar_grupos(dl, "asistencia_pct", "equipamiento_adecuado", "Asistencia según equipamiento"))
    with cb:
        mostrar(gr.ic_diferencia(t))
    if t["p"] < 0.05:
        st.success(
            f"**Interpretación:** como p {('< 0.001' if t['p'] < 0.001 else '= ' + fmt_p(t['p']))} es menor que 0.05, se rechaza H₀. "
            f"Los atletas de sedes con equipamiento adecuado asisten en promedio {t['dif']:.1f} puntos porcentuales más. "
            f"Con 95 % de confianza, la diferencia real está entre {t['ic'][0]:.1f} y {t['ic'][1]:.1f} puntos; el intervalo no incluye el cero."
        )
    else:
        st.info(
            f"**Interpretación:** como p = {fmt_p(t['p'])} no es menor que 0.05, no se rechaza H₀: no hay evidencia suficiente de diferencia. "
            f"El intervalo al 95 % [{t['ic'][0]:.1f}, {t['ic'][1]:.1f}] incluye el cero."
        )
    st.markdown("**Verificación de supuestos**")
    supuestos = pd.DataFrame([
        ["Independencia", "Cada atleta aparece una sola vez", "Se cumple por diseño"],
        ["Normalidad (Shapiro–Wilk)", f"p = {fmt_p(t['shapiro_p'][0])} (con) y {fmt_p(t['shapiro_p'][1])} (sin)",
         "Se cumple" if min(t["shapiro_p"]) >= 0.05 else "No se cumple estrictamente"],
        ["Varianzas iguales (Levene)", f"p = {fmt_p(t['levene_p'])}", "Se cumple" if t["levene_p"] >= 0.05 else "No se cumple"],
        ["Robustez: t de Welch", f"p = {fmt_p(t['welch_p'])}", "Misma conclusión" if (t["welch_p"] < 0.05) == (t["p"] < 0.05) else "Conclusión distinta"],
        ["Robustez: Mann–Whitney", f"p = {fmt_p(t['mannwhitney_p'])}", "Misma conclusión" if (t["mannwhitney_p"] < 0.05) == (t["p"] < 0.05) else "Conclusión distinta"],
    ], columns=["Supuesto / verificación", "Resultado", "Lectura"])
    st.dataframe(supuestos)
    if min(t["shapiro_p"]) < 0.05:
        st.caption(
            "La asistencia no es perfectamente normal (hay atletas con asistencia mucho menor que el resto). "
            "Con grupos de 71 y 49 atletas la prueba t es razonablemente robusta y las pruebas alternativas lo confirman."
        )
    st.caption(
        "Limitación: la diferencia entre sedes no prueba que el equipamiento sea la causa; las sedes también difieren en cercanía y en el tipo de atletas que reciben."
    )

    st.divider()
    st.subheader("B. Regresión lineal simple: ¿cuánto cae la asistencia por cada km?")
    st.markdown(
        "- **H₀:** no existe relación lineal entre distancia y asistencia (β₁ = 0).\n"
        "- **H₁:** sí existe relación lineal (β₁ ≠ 0)."
    )
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Pearson r", f"{reg['r']:.2f}")
    r2.metric("R²", f"{reg['r2']:.2f}")
    r3.metric("Pendiente", f"{reg['pendiente']:.2f} pts/km")
    r4.metric("Valor p", fmt_p(reg["p"]))
    st.markdown(
        f"Ecuación: **asistencia = {reg['intercepto']:.1f} {reg['pendiente']:+.2f} × distancia**. "
        f"IC 95 % de la pendiente: [{reg['ic_pendiente'][0]:.2f}, {reg['ic_pendiente'][1]:.2f}]."
    )
    dist_max = float(round(reg["x"].max(), 1))
    x_sim = st.slider("Simulador: distancia de un atleta a la cancha (km)", 0.5, dist_max, 3.0, 0.5)
    pred = max(0.0, min(100.0, an.predecir(reg, x_sim)))
    cr1, cr2 = st.columns([3, 2])
    with cr1:
        mostrar(gr.grafica_regresion(reg, x_sim))
    with cr2:
        st.metric(f"Asistencia esperada a {x_sim:.1f} km", f"{pred:.0f} %")
        st.caption("Valor esperado del modelo, no una predicción individual. Solo es válido dentro del rango observado de distancias.")
    if reg["p"] < 0.05:
        fuerza = "débil" if abs(reg["r"]) < 0.3 else ("moderada" if abs(reg["r"]) < 0.7 else "fuerte")
        sentido = "negativa" if reg["r"] < 0 else "positiva"
        st.success(
            f"**Interpretación:** correlación {sentido} y {fuerza} (r = {reg['r']:.2f}). Como p {('< 0.001' if reg['p'] < 0.001 else '= ' + fmt_p(reg['p']))}, se rechaza H₀. "
            f"Cada kilómetro adicional se asocia con {reg['pendiente']:.2f} puntos de asistencia, y la distancia explica solo el {100 * reg['r2']:.0f} % de la variación."
        )
    else:
        st.info("**Interpretación:** no se rechaza H₀; no hay evidencia de relación lineal entre distancia y asistencia.")
    st.markdown("**Verificación de supuestos**")
    mostrar(gr.supuestos_regresion(reg))
    st.markdown(
        f"- Normalidad de residuos (Shapiro–Wilk): p = {fmt_p(reg['shapiro_resid_p'])} → "
        f"{'se cumple' if reg['shapiro_resid_p'] >= 0.05 else 'no se cumple estrictamente'}.\n"
        f"- Varianza constante (Spearman |residuo| vs. ajustado): p = {fmt_p(reg['heterocedasticidad_p'])} → "
        f"{'se cumple' if reg['heterocedasticidad_p'] >= 0.05 else 'hay señales de heterocedasticidad'}.\n"
        f"- Linealidad: revisar la nube de puntos; la correlación de Spearman es {reg['spearman']:.2f}, "
        f"{'de signo y magnitud similares a Pearson' if abs(reg['spearman'] - reg['r']) < 0.2 else 'algo distinta de Pearson'}."
    )
    st.warning(
        "**Limitaciones:** correlación no implica causalidad. Otros factores (gasto, equipamiento, motivación) también influyen; "
        "los supuestos se cumplen solo de forma aproximada, así que las cifras son orientativas, no exactas."
    )

# ================================================================== U5
with tabs[4]:
    st.header("Segmentación con K-means")
    st.markdown(
        "Se agrupa a los atletas por **asistencia, distancia y gasto** (estandarizados) para descubrir perfiles que no se ven a simple vista "
        "y asignar a cada uno una acción distinta."
    )
    mostrar(gr.silueta_k(seg["df_k"], k_opt))
    mejor = seg["df_k"].loc[seg["df_k"]["Silueta promedio"].idxmax()]
    segundo = seg["df_k"][seg["df_k"]["k"] != k_opt]["Silueta promedio"].max()
    st.success(
        f"**¿Por qué k = {k_opt}?** Se probó k de 2 a 8 y el coeficiente de silueta promedio más alto fue {mejor['Silueta promedio']:.3f} con k = {k_opt} "
        f"(el siguiente mejor fue {segundo:.3f}). Un valor de {seg['silueta_global']:.2f} indica segmentos bien definidos y separados."
    )
    with st.expander("Ver tabla de silueta e inercia por k"):
        st.dataframe(seg["df_k"].round(3))

    sc1, sc2 = st.columns([3, 2])
    with sc1:
        mostrar(gr.dispersion_segmentos(seg["df_seg"], seg["centroides"]))
    with sc2:
        mostrar(gr.heatmap_perfil(seg["perfil_norm"]))

    st.subheader("Los segmentos y qué hacer con cada uno")
    for nombre, fila in perfil.iterrows():
        st.markdown(
            f"**{nombre}** · {int(fila['Atletas'])} atletas ({fila['% de atletas']:.0f} %)  \n"
            f"Asisten a {fila['Asistencia']:.0f} % de las sesiones, viven a {fila['Distancia']:.1f} km y gastan ${fila['Gasto']:,.0f} al mes.  \n"
            f"➡️ **Acción:** {fila['Acción propuesta']}"
        )
    elegido = st.selectbox("Consultar un segmento", list(perfil.index))
    f = perfil.loc[elegido]
    st.info(
        f"**{elegido}:** {int(f['Atletas'])} atletas · asistencia {f['Asistencia']:.0f} % · distancia {f['Distancia']:.1f} km · "
        f"gasto ${f['Gasto']:,.0f}.  \n**Acción:** {f['Acción propuesta']}"
    )
    st.caption("Los nombres se asignan automáticamente comparando cada centroide con el promedio general. K-means es una técnica exploratoria: los segmentos describen patrones, no destinos.")

# ================================================================== U6
with tabs[5]:
    st.header("Conclusión y recomendación")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Atletas analizados", len(dl))
    k2.metric("Asistencia promedio", f"{dl['asistencia_pct'].mean():.0f} %")
    k3.metric("Brecha por equipamiento", f"{t['dif']:.1f} pts")
    k4.metric("Segmentos hallados", k_opt)

    st.subheader("La historia en tres pasos")
    en_riesgo = perfil[perfil["Asistencia"] < dl["asistencia_pct"].mean()]
    pct_riesgo = en_riesgo["% de atletas"].sum()
    st.markdown(
        f"**1. ¿Qué pasa?** La asistencia promedio es {dl['asistencia_pct'].mean():.0f} %, pero esconde dos mundos: "
        f"{pct_riesgo:.0f} % de los atletas pertenece a segmentos que asisten por debajo del promedio.\n\n"
        f"**2. ¿Por qué?** Las sedes con equipamiento adecuado tienen {t['dif']:.1f} puntos más de asistencia "
        f"(IC 95 %: {t['ic'][0]:.1f} a {t['ic'][1]:.1f}), y cada km de distancia se asocia con {reg['pendiente']:.2f} puntos (r = {reg['r']:.2f}). "
        "Son asociaciones, no causas probadas.\n\n"
        f"**3. ¿Qué hacemos?** Dar apoyos distintos según el tipo de atleta, en lugar del mismo apoyo para todos."
    )
    cc1, cc2 = st.columns(2)
    with cc1:
        mostrar(gr.barras_segmento(perfil, "Asistencia", "Asistencia promedio por segmento (%)", "{:.0f}%"))
    with cc2:
        mostrar(gr.barras_segmento(perfil, "% de atletas", "Tamaño de cada segmento (% de atletas)", "{:.0f}%"))

    st.subheader("Recomendación sustentada")
    lejanos = perfil[perfil.index.str.startswith("Lejanos")]
    desmot = perfil[perfil.index.str.startswith("Cercanos desmotivados")]
    recs = [
        f"**Prioridad 1 · Infraestructura:** concentrar la inversión en equipar las sedes sin postes fijos, redes y balones reglamentarios. "
        f"La evidencia es la diferencia de {t['dif']:.1f} puntos (p {('< 0.001' if t['p'] < 0.001 else '= ' + fmt_p(t['p']))})."
    ]
    if len(lejanos):
        recs.append(
            f"**Prioridad 2 · Logística:** transporte compartido y horarios flexibles para el segmento «{lejanos.index[0]}» "
            f"({int(lejanos['Atletas'].iloc[0])} atletas, {lejanos['Distancia'].iloc[0]:.1f} km en promedio)."
        )
    if len(desmot):
        recs.append(
            f"**Prioridad 3 · Motivación:** entrevistas breves y dinámicas internas para «{desmot.index[0]}» "
            f"({int(desmot['Atletas'].iloc[0])} atletas): viven cerca pero asisten poco, así que la causa no parece ser la distancia."
        )
    recs.append("**Para los demás segmentos:** mantener lo que funciona y aprovecharlos como mentores y embajadores (ver acciones en la pestaña Segmentos).")
    for r in recs:
        st.markdown(f"- {r}")

    st.subheader("Límites del estudio")
    st.markdown(
        "- Estudio transversal: muestra asociaciones, no causalidad.\n"
        "- Solo se consideraron tres variables en K-means; otros factores (motivación, escuela, familia) no se midieron.\n"
        "- Los supuestos de la prueba t y de la regresión se cumplen de forma aproximada.\n"
        + ("- Los datos son sintéticos: las cifras ilustran el método y deben validarse con datos reales." if DATOS_SIMULADOS else "- Muestra no probabilística: generalizar con cautela.")
    )

# ================================================================== Seguridad
with tabs[6]:
    st.header("Seguridad: enmascaramiento de datos personales")
    st.markdown(
        "En el proyecto **no se guardan nombres reales**: cada atleta es solo un código. Esta sección demuestra una "
        "técnica de protección (*data masking*) que se aplicaría si algún día se consultaran nombres: la función muestra "
        "los datos **a medias**. De cada palabra conserva la primera y la última letra y oculta el resto con asteriscos."
    )
    nombre_demo = st.text_input("Escribe un nombre para enmascararlo", value="Jose Manuel Flores Vega")
    st.code(f"Original    : {nombre_demo}\nEnmascarado : {sg.enmascarar_nombre(nombre_demo)}")
    st.markdown("**Consulta SQL equivalente** (la función `enmascarar_nombre` se registra en la base de datos):")
    st.code(
        "SELECT id_atleta,\n"
        "       enmascarar_nombre(nombre_completo)  AS nombre_enmascarado,\n"
        "       enmascarar_telefono(telefono_tutor) AS telefono_enmascarado\n"
        "FROM datos_personales;",
        language="sql",
    )
    personales = sg.generar_datos_personales(df["id_atleta"]).head(8)
    tabla_seg = pd.DataFrame({
        "id_atleta": personales["id_atleta"],
        "Nombre original (ficticio)": personales["nombre_completo"],
        "Nombre enmascarado": personales["nombre_completo"].map(sg.enmascarar_nombre),
        "Teléfono enmascarado": personales["telefono_tutor"].map(sg.enmascarar_telefono),
    })
    st.dataframe(tabla_seg)
    st.caption("Los nombres y teléfonos de esta tabla son ficticios y solo sirven para demostrar la función.")
