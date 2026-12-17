# Artefacto de la tesis: perfiles distritales de dengue (Perú)

Notebook único: `notebook_tesis_dengue.ipynb` (ya ejecutado, con salidas).

## Cómo reproducir
1. Instalar con `python -m pip install --prefer-binary -r requirements.txt`.
   Desde Jupyter, ejecutar la celda de instalación inicial (`%pip install --upgrade pip`
   y `%pip install --prefer-binary -r requirements.txt`), reiniciar el kernel y continuar
   con la celda de librerías. El archivo selecciona `libpysal==4.8.1`, `esda==2.5.1`,
   `hdbscan==0.8.40` y NumPy 1.26 en Python 3.9; en Python >=3.10 conserva
   los requisitos de versiones más recientes. Descargar un paquete no significa
   que se haya instalado: la instalación debe terminar sin errores.
2. Copiar el CSV de datos abiertos en `data/raw/datos_abiertos_vigilancia_dengue_2000_2024.csv`.
3. (Opcional, recomendado) Colocar la población oficial distrito-año en
   `data/external/poblacion_distrital_oficial.csv` con columnas `ubigeo, ano, poblacion`.
   Si no existe, el notebook usa la aproximación documentada (densidad INEI 2020 × trayectoria departamental).
4. Ejecutar el notebook desde esta carpeta. Las fuentes de `data/external/` se descargan solas si faltan.

Si la sección 2.4 mostraba `LibrdataError: The file contains an unrecognized object`,
actualizar el notebook e instalar el lector desde Jupyter con `%pip install rdata==0.11.2`.
Después, volver a ejecutar la sección 2.4. La carga usa `rdata` para leer la
serialización R versión 3 del archivo original, conservando el cálculo poblacional.

**Prueba final una sola vez:** el resultado sumativo queda en `outputs/tablas/E5_prueba_final.csv`
y en ejecuciones siguientes se carga en lugar de recalcularse. Para rehacerla de forma deliberada:
`FORZAR_PRUEBA=1 jupyter nbconvert --execute ...` (y documentarlo).

## Capas
| Capa | Archivos |
|---|---|
| Bronze | `data/bronze/bronze_dengue_casos.parquet` + copias de las fuentes auxiliares |
| Silver | `silver_casos.parquet`, `silver_poblacion.parquet`, `silver_cartografia.gpkg`, `crosswalk_ubigeo_armonizado.csv` |
| Gold | `gold_distrito_semana.parquet`, `gold_distrito_anio.parquet`, `gold_features_por_corte.parquet`, `gold_resultados_reservados.parquet` |

## Productos
- `outputs/protocolo/`: ficha de registro de fuentes, registro de exclusiones, protocolo congelado (JSON + SHA-256), entorno.
- `outputs/tablas/`: búsqueda completa (144 configuraciones), finalistas, Pareto/TOPSIS, ablación, sensibilidad, prueba final, contraste espacial, veredicto de hipótesis.
- `outputs/fichas/`: fichas por perfil (CSV y Markdown).
- `outputs/figuras/`: figuras de los episodios E1–E5.
