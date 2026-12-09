# Music Release Prediction Dashboard · Pulso Musical

App interactiva en **Dash + Plotly** que compara, para cada canción, álbum y artista, las escuchas reales con las previsiones hechas **antes del estreno** (pre-release) y **después del estreno** (post-release).

- **App desplegada:** https://pulso-musical.onrender.com/
- **Datos:** panel de escuchas Music4All-Onion / LFM-2b (Last.fm), 2005-2020. La unidad son escuchas registradas en el panel, no streams comerciales.
- **Documentación completa de la app:** [`APP_README.md`](APP_README.md), con pestañas, reglas, comprobaciones y fuentes.
- **Propuesta inicial del proyecto:** [`README_propuesta.md`](README_propuesta.md)

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| `app.py` | App Dash: maquetación y callbacks de las 5 pestañas (Inicio, Canción, Álbum, Artista y Modelos). Expone `server = app.server` para gunicorn. |
| `logica.py` | Lógica de negocio: el mejor modelo por hito, las previsiones pre y post, los agregados de álbum y artista, y las métricas por bloques. |
| `datos.py` | Carga de los datos preparados (`datos_app/`). |
| `assets/pulso.css` | Estilos. |
| `datos_app/` | Datos ya preparados para la app (parquet, unos 15 MB). |
| `preparar_datos_app.py` | Genera `datos_app/` desde la base SQLite del proyecto, que no está en el repositorio por su tamaño. |
| `verificar_app.py` | 27 comprobaciones automáticas. La salida está en `verificacion_salida.txt`. |
| `data_exploration/` | Exploración y auditoría de los datos brutos, del SQLite de escuchas y de las etiquetas (notebooks y scripts). |
| `model/pre_release/` | XGBoost, MLP y comparativa (notebooks y `.py`), modelos entrenados (`catboost_modelos/`, `xgboost_modelos/`, `mlp_modelos/`) y resultados (métricas, validación cruzada y bootstrap). |
| `model/post_release/` | Actualización tras el estreno por cortes y horizontes, con selección en validación temporal (`config/` con los coeficientes guardados). |
| `model/exposicion/` | Variables de exposición del panel para los modelos pre-release. |
| `data_processing/` | Unión de Music4All, escuchas diarias, etiquetas por horizonte, variables pre-release y validación de fechas de estreno (notebooks y scripts; subcarpetas A y B con las auditorías). |
| `notebooks/` | Notebooks de Colab para abrir la app y regenerar los datos. |
| `capturas/` | Capturas de las 5 pestañas. |
| `Procfile`, `render.yaml`, `runtime.txt`, `requirements.txt` | Despliegue en Render con gunicorn. |

Los datos brutos (Music4All, LFM-2b y el volcado de MusicBrainz) **no se suben**. Pesan varios GB y su licencia no permite redistribuirlos.

## Ejecutar en local

```bash
pip install -r requirements.txt
python app.py              # http://127.0.0.1:8050
python verificar_app.py    # 27 comprobaciones
```

## Despliegue en Render

1. Abre Render, entra en **New → Web Service** y conecta este repositorio (rama `main`).
2. Usa la configuración que lee de `render.yaml`:
   - **Build:** `pip install -r requirements.txt`
   - **Start:** `gunicorn --timeout 600 app:server`
   - **Plan:** free
   - **Python:** 3.12.0
3. URL en producción: https://pulso-musical.onrender.com/
