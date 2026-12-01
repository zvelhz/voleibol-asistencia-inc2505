# Trabajo final INC-2505 · Asistencia en el voleibol juvenil de Cuautla

Dashboard en Streamlit con los análisis de las unidades 1 a 5 sobre una situación propia.

## Archivos
| Archivo | Para qué sirve |
|---|---|
| `app.py` | Dashboard de Streamlit (interfaz y narrativa) |
| `analisis.py` | Estadística descriptiva, limpieza, prueba t, regresión y K-means |
| `graficos.py` | Gráficas (matplotlib) |
| `seguridad.py` | Función de enmascaramiento de nombre y teléfono (se usa en la vista previa) |
| `generar_datos.py` | Genera `datos_voleibol.csv` (dataset sintético, semilla 42) |
| `datos_voleibol.csv` | Datos que lee la app |
| `requirements.txt` | Librerías que instala Streamlit Cloud |

## Probar en tu computadora
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Publicar en línea (Streamlit Community Cloud, gratis)
1. Crea un repositorio **público** en GitHub y sube **todos** los archivos de esta carpeta a la raíz del repositorio.
2. Entra a https://share.streamlit.io e inicia sesión con GitHub.
3. **Create app** → elige tu repositorio, rama `main` y archivo principal `app.py` → **Deploy**.
4. Espera a que termine la instalación y copia la URL pública para entregarla.

## Si vas a usar datos reales
1. Reemplaza `datos_voleibol.csv` conservando los mismos nombres de columna:
   `id_atleta, nombre_completo, telefono_tutor, categoria, edad, sede, equipamiento_adecuado (Sí/No), distancia_km, gasto_mensual_mxn, meses_en_equipo, asistencia_pct`.
2. En `app.py` cambia `DATOS_SIMULADOS = True` a `False`.
3. Revisa los textos de interpretación: algunos describen lo que se observa con los datos actuales.

> Con datos reales NO subas a un repositorio público el archivo con nombres y teléfonos: guarda solo la versión enmascarada.
