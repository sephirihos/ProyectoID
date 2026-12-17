# %% [markdown]
# # Modelo no supervisado espacio-temporal para perfiles distritales de dengue en el Perú
#
# **Notebook de ejecución del artefacto** — Tesis *Diseño y evaluación de un modelo de aprendizaje automático no supervisado con características espacio-temporales para identificar patrones epidemiológicos de dengue en los distritos del Perú* (UNMSM, FISI – Unidad de Posgrado).
#
# Este notebook implementa, de punta a punta, la canalización descrita en el **Capítulo III (Metodología)** del borrador *BorradorTesis 1.2 limpio*:
#
# | Bloque | Contenido | Actividad DSR (Peffers et al., 2007) | Episodio FEDS |
# |---|---|---|---|
# | 0 | Configuración, protocolo y entorno | Definición de objetivos | — |
# | 1 | **Capa Bronze**: ingesta cruda + ficha de registro de fuentes | Diseño y desarrollo | E1 |
# | 2 | **Capa Silver**: limpieza, validación, conciliación de ubigeos, denominadores, cartografía armonizada, registro de exclusiones | Diseño y desarrollo | E1 (HE1) |
# | 3 | **Capa Gold**: agregados distrito-semana / distrito-año, matrices de vecindad, atributos por corte temporal | Diseño y desarrollo | E2 (HE2) |
# | 4 | Fase de desarrollo: escalamiento, control de redundancia, pruebas de fuga | Diseño y desarrollo | E2 (HE2) |
# | 5 | Diseño factorial 4 × 3 + búsqueda de hiperparámetros con presupuesto común | Demostración | E3 (HE3) |
# | 6 | Selección multicriterio: filtro ε, frontera de Pareto, TOPSIS, sensibilidad a pesos | Evaluación | E3 (HE3) |
# | 7 | Ablación y sensibilidad (escalamiento, vecindad, semillas, ventana) | Evaluación | E4 (HE4) |
# | 8 | Prueba temporal final (una sola vez) | Evaluación sumativa | E5 (HE4, HE5) |
# | 9 | Contraste espacial (LISA, Gi*), fichas y mapas distritales | Comunicación | E5, E6 |
# | 10 | Veredicto de hipótesis y reproducibilidad | Comunicación | — |
#
# > **Nota de alcance.** El dataset entregado cubre **2000–2024**; el protocolo preliminar (Tabla 2) contemplaba 2015–2025. Conforme a la nota de la Tabla 2 y a la sección 1.5.2, los cortes se **redefinen antes de la evaluación final** y el cambio queda documentado en la celda de configuración (§0.2).

# %% [markdown]
# ## 0. Configuración y protocolo
# **Estructura esperada del proyecto** (el notebook se ejecuta desde la carpeta raíz):
# ```
# tesis_dengue/
# ├── notebook_tesis_dengue.ipynb
# ├── requirements.txt
# └── data/
#     ├── raw/datos_abiertos_vigilancia_dengue_2000_2024.csv   ← CSV de datosabiertos.gob.pe
#     └── external/                                              ← se descargan solos si faltan
# ```
# Instalación (una vez): `pip install -r requirements.txt`
#
# ### 0.1 Librerías

# %%
import os, sys, json, time, hashlib, platform, warnings, tracemalloc, datetime as dt, shutil, urllib.request
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors, BallTree
from joblib import Parallel, delayed

try:
    import hdbscan as hdbscan_lib          # McInnes et al. (2017)
    HDBSCAN_IMPL = f"hdbscan {getattr(hdbscan_lib, '__version__', '0.8.x')}"
except ImportError:                         # respaldo: implementación de scikit-learn
    hdbscan_lib = None
    from sklearn.cluster import HDBSCAN as SkHDBSCAN
    HDBSCAN_IMPL = "sklearn.cluster.HDBSCAN"

import geopandas as gpd
import libpysal
from esda.moran import Moran_Local, Moran
from esda.getisord import G_Local

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 200)
print("Python", sys.version.split()[0], "| HDBSCAN:", HDBSCAN_IMPL)

# %% [markdown]
# ### 0.2 Parámetros del protocolo (fijados **antes** de consultar el periodo de prueba)
#
# **Redefinición de cortes (documentada).** Como el insumo termina en 2024, se conserva la estructura de la Tabla 2 con el último año disponible como prueba:
#
# | Fase | Información para construir atributos | Año de resultado (t + 1) | Uso |
# |---|---|---|---|
# | Desarrollo | cortes 2015–2020 | 2016–2021 | Diseño de transformaciones, ajuste de escaladores, rejillas, depuración |
# | Selección | hasta 2021 y hasta 2022 | 2022 y 2023 | Elección de configuraciones e hiperparámetros |
# | Prueba final | hasta 2023 | 2024 | Evaluación sumativa, **ejecutada una sola vez** |
#
# Si se incorpora 2025 en el futuro, basta con cambiar `TEST_CUTS = [2023, 2024]` y `ULTIMO_ANIO = 2025`.

# %%
ROOT = Path.cwd()
SEED = 20261128
rng_global = np.random.default_rng(SEED)

# --- Fuente principal --------------------------------------------------------
RAW_CANDIDATES = [ROOT / "data/raw/datos_abiertos_vigilancia_dengue_2000_2024.csv",
                  Path("/mnt/user-data/uploads/datos_abiertos_vigilancia_dengue_2000_2024__1_.csv")]
RAW_CSV = next((p for p in RAW_CANDIDATES if p.exists()), RAW_CANDIDATES[0])
URL_FUENTE = "https://www.datosabiertos.gob.pe/dataset/vigilancia-epidemiol%C3%B3gica-de-dengue"
FECHA_CORTE_FUENTE = "COMPLETAR: fecha de descarga del CSV de datosabiertos.gob.pe"   # sección 3.9

# --- Fuentes auxiliares (población y cartografía) ---------------------------
EXTERNAL = {
    "cartografia": ("https://raw.githubusercontent.com/juaneladio/peru-geojson/master/peru_distrital_simple.geojson",
                    ROOT / "data/external/peru_distrital_simple.geojson"),
    "ubigeo":      ("https://raw.githubusercontent.com/jmcastagnetto/ubigeo-peru-aumentado/main/ubigeo_distrito.csv",
                    ROOT / "data/external/ubigeo_distrito.csv"),
    "pob_depto":   ("https://raw.githubusercontent.com/avallecam/cdcper/master/data/denominadores_departamento_2000_2020_peru.rda",
                    ROOT / "data/external/denominadores_departamento_2000_2020_peru.rda"),
}
# Si se dispone del archivo oficial INEI/MINSA (ubigeo, ano, poblacion), colóquelo aquí y será usado con prioridad:
POB_OFICIAL = ROOT / "data/external/poblacion_distrital_oficial.csv"

# --- Periodo y partición temporal -------------------------------------------
PRIMER_ANIO, ULTIMO_ANIO = 2000, 2024
W_YEARS = 5                     # ventana retrospectiva (años) para atributos temporales
W_SEASON_GRID = [4, 8, 12]      # candidatos de ventana estacional (se fija en desarrollo)
DEV_CUTS = list(range(2015, 2021))
SEL_CUTS = [2021, 2022]
TEST_CUTS = [2023]
ALL_CUTS = DEV_CUTS + SEL_CUTS + TEST_CUTS

# --- Diseño experimental ----------------------------------------------------
BUDGET = 12                     # presupuesto común de hiperparámetros por combinación
N_BOOT_SEARCH = 30              # réplicas bootstrap en la búsqueda (cribado)
N_BOOT = 200                    # réplicas bootstrap para finalistas (sección 3.7)
N_INIT_KMEANS = 10
CORR_MAX = 0.90                 # HE2: |r| < 0.90 entre atributos retenidos
KNN_K = 6                       # vecindad alternativa (sensibilidad)
N_PERM = 999                    # permutaciones LISA / Gi*

# --- Restricciones ε (filtro de configuraciones degeneradas, sección 2.2.14) -
MIN_COBERTURA = 0.50          # "casi todas las unidades a ruido" = más de la mitad (la cobertura además pondera en TOPSIS)
MIN_GRUPOS = 2
MAX_GRUPOS = 15
MAX_SHARE_GRUPO = 0.90

# --- TOPSIS: criterios, sentido y pesos preespecificados (sección 2.2.13) ---
CRITERIOS = {   # nombre: (sentido, peso)
    "silhouette_comun": ("max", 0.10),
    "davies_bouldin_comun": ("min", 0.05),
    "cobertura": ("max", 0.15),
    "ari_boot": ("max", 0.15),
    "jaccard_medio": ("max", 0.15),
    "ganancia_eps2": ("max", 0.30),
    "tiempo_s": ("min", 0.10),
}
assert abs(sum(w for _, w in CRITERIOS.values()) - 1) < 1e-9
UMBRAL_JACCARD = 0.75           # Hennig (2007)
UMBRAL_CONCILIACION = 0.95      # HE1

DIRS = {k: ROOT / v for k, v in {"bronze": "data/bronze", "silver": "data/silver", "gold": "data/gold",
                                  "fig": "outputs/figuras", "tab": "outputs/tablas", "fichas": "outputs/fichas",
                                  "prot": "outputs/protocolo"}.items()}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

PROTOCOLO = dict(seed=SEED, w_years=W_YEARS, w_season_grid=W_SEASON_GRID, dev_cuts=DEV_CUTS, sel_cuts=SEL_CUTS,
                 test_cuts=TEST_CUTS, budget=BUDGET, n_boot_search=N_BOOT_SEARCH, n_boot=N_BOOT,
                 corr_max=CORR_MAX, knn_k=KNN_K, filtros=dict(min_cobertura=MIN_COBERTURA, min_grupos=MIN_GRUPOS,
                 max_grupos=MAX_GRUPOS, max_share=MAX_SHARE_GRUPO), criterios=CRITERIOS,
                 umbral_jaccard=UMBRAL_JACCARD, umbral_conciliacion=UMBRAL_CONCILIACION)
print("Fuente:", RAW_CSV)
print(json.dumps({k: PROTOCOLO[k] for k in ["dev_cuts", "sel_cuts", "test_cuts", "budget", "n_boot"]}, indent=1))

# %% [markdown]
# ### 0.3 Utilidades comunes (gráficos, hashing, calendario epidemiológico)

# %%
PALETA = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRIS_RUIDO, GRIS_SININFO, TXT2 = "#9c9c9c", "#eeeeee", "#666666"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#bbbbbb", "axes.titleweight": "bold", "font.size": 9.5,
                     "lines.linewidth": 2, "axes.prop_cycle": matplotlib.cycler(color=PALETA)})

def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

def guardar_fig(fig, nombre):
    fig.savefig(DIRS["fig"] / f"{nombre}.png", bbox_inches="tight", dpi=150)
    plt.show()

def inicio_semana1(y):
    """Inicio (domingo) de la semana epidemiológica 1 del año y (calendario CDC/MMWR usado por CDC Perú)."""
    j1 = dt.date(y, 1, 1)
    wd = (j1.weekday() + 1) % 7          # domingo = 0
    return j1 - dt.timedelta(days=wd) if wd <= 3 else j1 + dt.timedelta(days=7 - wd)

def semanas_epi(y):
    return (inicio_semana1(y + 1) - inicio_semana1(y)).days // 7

N_SEMANAS = {y: semanas_epi(y) for y in range(PRIMER_ANIO, ULTIMO_ANIO + 2)}
print("Años con 53 semanas epidemiológicas:", [y for y, n in N_SEMANAS.items() if n == 53])

# %% [markdown]
# ---
# ## 1. Capa **Bronze** — ingesta cruda e inmutable
#
# La capa Bronze conserva los datos **tal como llegan** (todas las columnas como texto, sin limpieza), añadiendo solo metadatos de linaje: identificador de fila, archivo de origen, suma de verificación y marca de ingesta. Se registran también las fuentes auxiliares. Se materializa en Parquet y se genera la **ficha de registro de fuentes** (sección 3.9).

# %%
def asegurar_externo(nombre):
    url, dest = EXTERNAL[nombre]
    if not dest.exists():
        print(f"Descargando {nombre} desde {url} ...")
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    return dest

for k in EXTERNAL:
    asegurar_externo(k)

t0 = time.time()
bronze = pd.read_csv(RAW_CSV, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
SHA_RAW = sha256(RAW_CSV)
bronze.insert(0, "_row_id", np.arange(len(bronze), dtype=np.int64))
bronze["_source_file"] = RAW_CSV.name
bronze["_sha256"] = SHA_RAW
bronze["_ingest_ts"] = dt.datetime.now().isoformat(timespec="seconds")
bronze.to_parquet(DIRS["bronze"] / "bronze_dengue_casos.parquet", index=False)
for k, (url, p) in EXTERNAL.items():
    shutil.copy(p, DIRS["bronze"] / p.name)
print(f"Bronze: {len(bronze):,} filas × {bronze.shape[1]} columnas en {time.time()-t0:.1f}s")
bronze.head()

# %%
registro_fuentes = [dict(fuente="Vigilancia epidemiológica de dengue (MINSA – CDC Perú)", url=URL_FUENTE,
                         archivo=RAW_CSV.name, sha256=SHA_RAW, bytes=RAW_CSV.stat().st_size, filas=len(bronze),
                         fecha_corte=FECHA_CORTE_FUENTE, uso="Numerador (casos notificados)")]
usos = {"cartografia": "Límites distritales: conciliación de ubigeos y matrices de vecindad",
        "ubigeo": "Tabla de ubigeos INEI/RENIEC: coordenadas, superficie y densidad 2020 (denominador base)",
        "pob_depto": "Población departamental 2000–2020 (INEI) para la trayectoria anual del denominador"}
for k, (url, p) in EXTERNAL.items():
    registro_fuentes.append(dict(fuente=k, url=url, archivo=p.name, sha256=sha256(p), bytes=p.stat().st_size,
                                 filas=None, fecha_corte=dt.date.fromtimestamp(p.stat().st_mtime).isoformat(), uso=usos[k]))
registro_fuentes = pd.DataFrame(registro_fuentes)
registro_fuentes.to_csv(DIRS["prot"] / "ficha_registro_fuentes.csv", index=False)
registro_fuentes[["fuente", "archivo", "sha256", "bytes", "filas", "uso"]]

# %% [markdown]
# **Diccionario de datos (Bronze).**
#
# | Campo | Descripción | Observación de auditoría |
# |---|---|---|
# | departamento, provincia, distrito | Lugar probable de infección | Se contrastan con el ubigeo |
# | localidad, localcod | Localidad y código | No se usan (granularidad sub-distrital, campos incompletos) |
# | enfermedad / diagnostic | Forma clínica y código CIE-10 (A97.0 sin signos de alarma, A97.1 con signos, A97.2 grave) | Se verifica su correspondencia |
# | ano, semana | Año y semana epidemiológica de inicio de síntomas | Se valida contra el calendario epidemiológico |
# | diresa | Código de DIRESA/GERESA notificante | |
# | ubigeo | Código INEI de 6 dígitos del distrito | Clave de integración |
# | edad, tipo_edad | Edad y unidad (A años, M meses, D días) | Se convierte a años |
# | sexo | M / F | |
#
# ⚠️ El CSV abierto **no incluye el tipo de diagnóstico (confirmado / probable / sospechoso)** mencionado en la sección 3.6. Por ello no es posible aplicar el filtro de la sección 3.8 ni el análisis de sensibilidad "solo confirmados"; se analizan todos los registros publicados y la limitación se reporta.

# %% [markdown]
# ---
# ## 2. Capa **Silver** — limpieza, validación y conciliación (OE1 · E1 · HE1)
# ### 2.1 Tipificación y reglas de calidad sobre los casos

# %%
EXCLUSIONES = []           # registro de exclusiones: etapa, motivo, n

def excluir(df, mask, etapa, motivo):
    n = int(mask.sum())
    EXCLUSIONES.append(dict(etapa=etapa, motivo=motivo, registros=n))
    return df.loc[~mask].copy()

s = bronze.drop(columns=["_source_file", "_sha256", "_ingest_ts"]).copy()
for c in ["departamento", "provincia", "distrito", "localidad", "enfermedad", "diagnostic", "tipo_edad", "sexo", "ubigeo", "diresa"]:
    s[c] = s[c].str.strip().str.upper()
s["ano"] = pd.to_numeric(s["ano"], errors="coerce").astype("Int64")
s["semana"] = pd.to_numeric(s["semana"], errors="coerce").astype("Int64")
s["edad"] = pd.to_numeric(s["edad"], errors="coerce")

n_inicial = len(s)
EXCLUSIONES.append(dict(etapa="0. Bronze", motivo="Registros ingresados", registros=n_inicial))

# Regla 1: ubigeo con formato válido (6 dígitos)
s = excluir(s, ~s["ubigeo"].str.fullmatch(r"\d{6}"), "1. Formato", "Ubigeo ausente o con formato inválido")
# Regla 2: año dentro del periodo de la fuente
s = excluir(s, s["ano"].isna() | ~s["ano"].between(PRIMER_ANIO, ULTIMO_ANIO), "1. Formato", "Año ausente o fuera de rango")
# Regla 3: semana epidemiológica 1–53
s = excluir(s, s["semana"].isna() | ~s["semana"].between(1, 53), "1. Formato", "Semana ausente o fuera de 1–53")

# Regla 4 (bandera, no excluye): semana 53 en años de 52 semanas -> se recodifica a la última semana válida
s["n_semanas_anio"] = s["ano"].map(N_SEMANAS).astype(int)
s["flag_semana_recodificada"] = s["semana"] > s["n_semanas_anio"]
s.loc[s["flag_semana_recodificada"], "semana"] = s.loc[s["flag_semana_recodificada"], "n_semanas_anio"]

# Regla 5 (bandera): consistencia CIE-10 ↔ forma clínica
mapa_cie = {"A97.0": "DENGUE SIN SIGNOS DE ALARMA", "A97.1": "DENGUE CON SIGNOS DE ALARMA", "A97.2": "DENGUE GRAVE"}
s["flag_cie_inconsistente"] = s["diagnostic"].map(mapa_cie) != s["enfermedad"]

# Regla 6 (bandera): edad en años; valores imposibles -> NaN
factor = s["tipo_edad"].map({"A": 1.0, "M": 1 / 12, "D": 1 / 365.25})
s["edad_anios"] = s["edad"] * factor
s["flag_edad_invalida"] = s["edad_anios"].isna() | ~s["edad_anios"].between(0, 110)
s.loc[s["flag_edad_invalida"], "edad_anios"] = np.nan

# Regla 7 (bandera): sexo
s["flag_sexo_invalido"] = ~s["sexo"].isin(["M", "F"])

# Regla 8 (bandera, NO excluye): filas idénticas en todos los campos.
# Sin identificador personal no se puede afirmar que sean duplicados verdaderos (sección 2.2.6).
campos_dup = ["departamento", "provincia", "distrito", "localidad", "enfermedad", "ano", "semana", "diagnostic",
              "diresa", "ubigeo", "localcod", "edad", "tipo_edad", "sexo"]
s["flag_fila_repetida"] = s.duplicated(subset=campos_dup, keep="first")

banderas = s.filter(like="flag_").sum().rename("registros").to_frame()
banderas["%"] = (100 * banderas["registros"] / len(s)).round(3)
banderas

# %% [markdown]
# ### 2.2 Conciliación de ubigeos con la cartografía oficial y armonización territorial
#
# La cartografía base contiene los límites distritales anteriores a la creación de varias circunscripciones recientes. Regla adoptada (sección 3.6): **los distritos creados durante el periodo se integran a su distrito de origen**. El distrito de origen se determina automáticamente ubicando la capital del distrito nuevo (coordenadas INEI) dentro de los polígonos de la cartografía base; los casos sin coordenadas se resuelven con una tabla manual documentada.

# %%
geo = gpd.read_file(EXTERNAL["cartografia"][1])[["IDDIST", "NOMBDEP", "NOMBPROV", "NOMBDIST", "geometry"]]
geo = geo.rename(columns={"IDDIST": "ubigeo_h", "NOMBDEP": "dep", "NOMBPROV": "prov", "NOMBDIST": "dist"}).set_crs(4326, allow_override=True)
ubi = pd.read_csv(EXTERNAL["ubigeo"][1], dtype={"inei": str, "reniec": str})
for c in ["superficie", "pob_densidad_2020", "latitude", "longitude"]:
    ubi[c] = pd.to_numeric(ubi[c], errors="coerce")
ubi = ubi.dropna(subset=["inei"])
ubi["pob2020"] = ubi["pob_densidad_2020"] * ubi["superficie"]

# Geometrías vacías en la cartografía base: se aproximan con un círculo de área igual a la superficie oficial,
# centrado en la capital distrital (aproximación documentada; su vecindad se define por k vecinos más cercanos).
vacias = geo.geometry.isna() | geo.geometry.is_empty
GEOM_APROX = list(geo.loc[vacias, "ubigeo_h"])
if vacias.any():
    ref = ubi.set_index("inei").loc[GEOM_APROX]
    circ = gpd.GeoSeries(gpd.points_from_xy(ref.longitude, ref.latitude), crs=4326).to_crs(32718)
    circ = circ.buffer(np.sqrt(ref.superficie.values / np.pi) * 1000).to_crs(4326)
    geo.loc[vacias, "geometry"] = circ.values
print("Distritos con geometría vacía aproximada:", GEOM_APROX)
geo["geometry"] = geo.geometry.make_valid()
geo = geo.dissolve(by="ubigeo_h", as_index=False, aggfunc="first")

def solo_poligonos(g):
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.ops import unary_union
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    partes = [p for p in getattr(g, "geoms", []) if isinstance(p, (Polygon, MultiPolygon))]
    return unary_union(partes)

geo["geometry"] = geo.geometry.apply(solo_poligonos)
assert geo.geom_type.isin(["Polygon", "MultiPolygon"]).all()
set_geo = set(geo["ubigeo_h"])
nuevos = ubi.loc[~ubi["inei"].isin(set_geo)].copy()
pts = gpd.GeoDataFrame(nuevos, geometry=gpd.points_from_xy(nuevos["longitude"], nuevos["latitude"]), crs=4326)
pts = gpd.sjoin(pts, geo[["ubigeo_h", "geometry"]], how="left", predicate="within")
# capitales sobre el límite: polígono más cercano (en coordenadas proyectadas, km)
faltan = pts["ubigeo_h"].isna() & pts["latitude"].notna()
if faltan.any():
    geo_m = geo.to_crs(32718)
    for i in pts.index[faltan]:
        p = gpd.GeoSeries([pts.loc[i, "geometry"]], crs=4326).to_crs(32718).iloc[0]
        pts.loc[i, "ubigeo_h"] = geo_m.loc[geo_m.distance(p).idxmin(), "ubigeo_h"]
crosswalk = pts[["inei", "distrito", "ubigeo_h"]].rename(columns={"inei": "ubigeo", "distrito": "nombre"})
crosswalk["metodo"] = "capital dentro del polígono de origen"
# Distritos nuevos sin coordenadas en la tabla INEI: origen asignado manualmente según su ley de creación.
# "verificar" = asignación por límites descritos en la ley; confirmar con el Boletín INEI de distritos creados.
MANUAL = {
    "130112": ("ALTO TRUJILLO", "130102", "Ley 31644 (2022): desmembrado de El Porvenir"),
    "080914": ("MEGANTONI", "080902", "Ley 30481 (2016): desmembrado de Echarate"),
    "080915": ("KUMPIRUSHIATO", "080907", "Ley 31142 (2021): Kimbiri (verificar)"),
    "080916": ("CIELO PUNCO", "080907", "Ley 31162 (2021): Kimbiri (verificar)"),
    "080917": ("MANITEA", "080907", "Ley 31163 (2021): administración transitoria por Kimbiri"),
    "080918": ("UNION ASHANINKA", "080910", "Ley 31197 (2021): Pichari (verificar)"),
    "100609": ("PUEBLO NUEVO", "100604", "Ley 30440 (2016): José Crespo y Castillo (verificar)"),
    "221006": ("SANTA LUCIA", "221005", "Ley 31128 (2021): 21 % del área de Uchiza"),
    "250306": ("HUIPOCA", "250301", "Ley 31133 (2021): Padre Abad (verificar)"),
    "250307": ("BOQUERON", "250301", "Ley 31141 (2021): desmembrado de Padre Abad"),
    "050512": ("UNION PROGRESO", "050502", "Ley 31118 (2021): Anco (verificar)"),
    "050513": ("RIO MAGDALENA", "050507", "Ley (2021): Santa Rosa (verificar)"),
}
crosswalk = crosswalk[~crosswalk["ubigeo"].isin(MANUAL)]
for k, (nom, dest, met) in MANUAL.items():
    crosswalk.loc[len(crosswalk)] = [k, nom, dest, met]
crosswalk = pd.concat([pd.DataFrame({"ubigeo": sorted(set_geo), "nombre": None, "ubigeo_h": sorted(set_geo),
                                     "metodo": "idéntico en cartografía"}), crosswalk], ignore_index=True)
crosswalk = crosswalk.drop_duplicates("ubigeo")
crosswalk.to_csv(DIRS["silver"] / "crosswalk_ubigeo_armonizado.csv", index=False)
print(f"Cartografía base: {len(geo)} distritos | distritos nuevos integrados a su origen: {(crosswalk.metodo != 'idéntico en cartografía').sum()}")
crosswalk.loc[crosswalk.metodo != "idéntico en cartografía"].merge(
    geo[["ubigeo_h", "dist"]], on="ubigeo_h").rename(columns={"dist": "distrito_origen"}).head(15)

# %%
s["concilia_directo"] = s["ubigeo"].isin(set_geo)
s = s.merge(crosswalk[["ubigeo", "ubigeo_h"]], on="ubigeo", how="left")
s = excluir(s, s["ubigeo_h"].isna(), "2. Conciliación", "Ubigeo no conciliable con la cartografía")
# consistencia del departamento declarado frente al ubigeo (bandera)
dep_ubi = dict(zip(ubi["inei"], ubi["departamento"]))
s["flag_departamento_inconsistente"] = s["ubigeo"].map(dep_ubi).fillna(s["departamento"]) != s["departamento"]

tasa_directa = s["concilia_directo"].sum() / n_inicial
tasa_armonizada = len(s) / n_inicial
print(f"Casos conciliados directamente con la cartografía: {tasa_directa:.2%}")
print(f"Casos conciliados tras armonización territorial:    {tasa_armonizada:.2%}")

# %% [markdown]
# ### 2.3 Definición analítica de caso
# Todos los registros publicados de dengue (A97.0, A97.1, A97.2). La fuente abierta no permite separar sospechosos; se deja la etapa registrada para el diagrama de flujo.

# %%
EXCLUSIONES.append(dict(etapa="3. Definición de caso", motivo="Sospechosos (campo no disponible en la fuente abierta)", registros=0))
silver_casos = s[["_row_id", "ubigeo", "ubigeo_h", "departamento", "provincia", "distrito", "ano", "semana", "enfermedad",
                  "diagnostic", "diresa", "edad_anios", "sexo"] + [c for c in s.columns if c.startswith("flag_")]].copy()
silver_casos.to_parquet(DIRS["silver"] / "silver_casos.parquet", index=False)
print(f"Silver casos: {len(silver_casos):,} registros | {silver_casos.ubigeo_h.nunique()} distritos armonizados con casos")

# %% [markdown]
# ### 2.4 Denominadores poblacionales distrito-año
#
# Prioridad: (1) archivo oficial `poblacion_distrital_oficial.csv` si existe; (2) **aproximación documentada**:
# $P(d,t) = P(d,2020)\cdot \dfrac{P_{dep}(t)}{P_{dep}(2020)}$, con $P(d,2020)$ = densidad INEI 2020 × superficie, la trayectoria departamental INEI 2000–2020 y, para 2021–2024, el crecimiento geométrico departamental 2015–2020. Los distritos nuevos suman su población a la de su distrito de origen. **No se imputa incidencia** donde no hay población válida (sección 2.2.2).

# %%
anios = list(range(PRIMER_ANIO, ULTIMO_ANIO + 1))
if POB_OFICIAL.exists():
    po = pd.read_csv(POB_OFICIAL, dtype={"ubigeo": str})
    po = po.merge(crosswalk[["ubigeo", "ubigeo_h"]], on="ubigeo", how="inner")
    silver_pob = po.groupby(["ubigeo_h", "ano"], as_index=False)["poblacion"].sum()
    FUENTE_POB = "oficial"
else:
    try:
        import rdata
    except ImportError as exc:
        raise ImportError("Instala el lector con %pip install rdata==0.11.2 y vuelve a ejecutar esta celda.") from exc
    # El archivo usa serialización R versión 3, no compatible con este pyreadr.
    # Las clases tibble se convierten con el constructor estándar de data.frame.
    constructores_r = dict(rdata.conversion.DEFAULT_CLASS_MAP)
    for clase in ("tbl_df", "tbl"):
        constructores_r[clase] = constructores_r["data.frame"]
    objetos_r = rdata.read_rda(EXTERNAL["pob_depto"][1], constructor_dict=constructores_r)
    rda = objetos_r["denominadores_departamento_2000_2020_peru"]
    pdep = rda.assign(year=rda["year"].astype(int)).groupby(["departamento", "year"], observed=True)["pop"].sum().unstack()
    g = (pdep[2020] / pdep[2015]) ** (1 / 5) - 1
    for y in range(2021, ULTIMO_ANIO + 1):
        pdep[y] = pdep[2020] * (1 + g) ** (y - 2020)
    factor_dep = pdep.div(pdep[2020], axis=0)
    ubi_h = ubi.merge(crosswalk[["ubigeo", "ubigeo_h"]], left_on="inei", right_on="ubigeo", how="inner")
    p20 = ubi_h.groupby("ubigeo_h")["pob2020"].sum(min_count=1)
    base = geo[["ubigeo_h", "dep"]].assign(p2020=lambda d: d["ubigeo_h"].map(p20))
    filas = [base.assign(ano=y, poblacion=base["p2020"] * base["dep"].map(factor_dep[y])) for y in anios]
    silver_pob = pd.concat(filas)[["ubigeo_h", "ano", "poblacion"]]
    FUENTE_POB = "aproximación (densidad INEI 2020 × trayectoria departamental)"
silver_pob["poblacion_valida"] = silver_pob["poblacion"].notna() & (silver_pob["poblacion"] > 0)
silver_pob.to_parquet(DIRS["silver"] / "silver_poblacion.parquet", index=False)
print("Fuente de población:", FUENTE_POB)
print(silver_pob.groupby("ano")["poblacion"].sum().loc[[2000, 2010, 2017, 2020, 2024]].round(-3))
print("Distritos sin población válida:", silver_pob.loc[~silver_pob.poblacion_valida, "ubigeo_h"].nunique())

# %% [markdown]
# ### 2.5 Cartografía armonizada (Silver)

# %%
silver_geo = geo.copy()
silver_geo.to_file(DIRS["silver"] / "silver_cartografia.gpkg", driver="GPKG")
cent = silver_geo.to_crs(32718).centroid.to_crs(4326)
silver_geo["lat"], silver_geo["lon"] = cent.y, cent.x
print(silver_geo.shape)

# %% [markdown]
# ### 2.6 Informe de auditoría (E1) y diagrama de flujo de exclusiones

# %%
excl = pd.DataFrame(EXCLUSIONES)
excl.to_csv(DIRS["prot"] / "registro_exclusiones.csv", index=False)
display_cols = excl.copy()
display_cols["restantes"] = n_inicial - display_cols["registros"].where(display_cols["etapa"] != "0. Bronze", 0).cumsum()
display_cols

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
for ax in axes:
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)

def caja(ax, y, titulo, n, sub=None):
    ax.add_patch(mpatches.FancyBboxPatch((0.02, y - 0.055), 0.50, 0.11, boxstyle="round,pad=0.01", fc="#f4f7fb", ec="#bbbbbb"))
    ax.text(0.04, y + 0.012, titulo, fontsize=8.8, va="center", color="#191919")
    ax.text(0.04, y - 0.030, f"n = {n:,}", fontsize=9.5, va="center", weight="bold")
    if sub:
        ax.text(0.56, y, sub, fontsize=8.2, va="center", color=TXT2)

rest = n_inicial
ys = np.linspace(0.90, 0.10, len(EXCLUSIONES))
caja(axes[0], ys[0], "Registros en Bronze", n_inicial)
for y, r in zip(ys[1:], EXCLUSIONES[1:]):
    rest -= r["registros"]
    caja(axes[0], y, f"Tras etapa «{r['etapa']}»", rest, f"excluidos: {r['registros']:,}\n{r['motivo']}")
axes[0].set_title("Registros (Bronze → Silver)", loc="left")
n_cs = silver_casos.ubigeo_h.nunique()
pasos_d = [("En la cartografía armonizada", len(geo), None),
           ("Con ≥ 1 caso notificado (2000–2024)", n_cs, None),
           ("Con casos y población válida", int(silver_pob.groupby("ubigeo_h").poblacion_valida.all().loc[sorted(silver_casos.ubigeo_h.unique())].sum()), None)]
for y, (tt, n, sub) in zip(np.linspace(0.90, 0.40, len(pasos_d)), pasos_d):
    caja(axes[1], y, tt, n, sub)
axes[1].text(0.02, 0.18, f"Sin ninguna notificación: {len(geo) - n_cs:,} distritos (se mapean como «sin información»).\nLa elegibilidad por corte (≥ 1 caso en la ventana [t − 4, t])\nse reporta en la sección 4.2.", fontsize=8.5, color=TXT2)
axes[1].set_title("Distritos", loc="left")
guardar_fig(fig, "E1_flujo_exclusiones")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
cy = silver_casos.groupby("ano").size()
axes[0].bar(cy.index, cy.values, color=PALETA[0], width=0.8)
axes[0].set_title("Casos notificados por año"); axes[0].set_ylabel("casos")
for y in [2018]:
    axes[0].annotate("año atípicamente bajo", (y, cy[y]), xytext=(y - 6, cy.max() * 0.5),
                     arrowprops=dict(arrowstyle="-", color=TXT2), color=TXT2, fontsize=8)
hm = silver_casos.groupby(["ano", "semana"]).size().unstack(fill_value=0)
im = axes[1].imshow(np.log1p(hm.values), aspect="auto", cmap="Blues", extent=[0.5, 53.5, hm.index.max() + .5, hm.index.min() - .5])
axes[1].set_title("log(1 + casos) por año y semana epidemiológica"); axes[1].set_xlabel("semana"); axes[1].grid(False)
fig.colorbar(im, ax=axes[1], shrink=0.8)
guardar_fig(fig, "E1_casos_anio_semana")

# %%
# Prueba de reproducción: reconstruir Silver desde el CSV original debe producir el mismo resultado
def huella(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df.reset_index(drop=True).astype(str), index=False).values.tobytes()).hexdigest()

HUELLA_SILVER = huella(silver_casos[["_row_id", "ubigeo_h", "ano", "semana"]])
chk = pd.read_csv(RAW_CSV, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False, usecols=["ubigeo", "ano", "semana"])
chk["_row_id"] = np.arange(len(chk))
chk["ubigeo"] = chk.ubigeo.str.strip()
chk = chk[chk.ubigeo.str.fullmatch(r"\d{6}")].merge(crosswalk[["ubigeo", "ubigeo_h"]].dropna(), on="ubigeo")
chk["ano"] = chk.ano.astype(int); chk["semana"] = chk.semana.astype(int)
chk["semana"] = np.minimum(chk["semana"], chk["ano"].map(N_SEMANAS))
chk = chk.sort_values("_row_id")[["_row_id", "ubigeo_h", "ano", "semana"]]
chk["ano"] = chk["ano"].astype("Int64"); chk["semana"] = chk["semana"].astype("Int64")
reproduce = huella(chk) == HUELLA_SILVER
print("Huella Silver:", HUELLA_SILVER[:16], "| reconstrucción independiente idéntica:", reproduce)

# %%
HE1 = dict(
    conciliacion_casos=tasa_armonizada, conciliacion_directa=tasa_directa,
    exclusiones_documentadas=bool(excl["motivo"].notna().all()), reproduccion_exacta=bool(reproduce))
HE1["cumple"] = HE1["conciliacion_casos"] >= UMBRAL_CONCILIACION and HE1["exclusiones_documentadas"] and HE1["reproduccion_exacta"]
pd.Series(HE1, name="HE1 – auditoría E1").to_frame()

# %% [markdown]
# ---
# ## 3. Capa **Gold** — agregados analíticos y atributos por corte temporal (OE2)
# ### 3.1 Distrito-semana y distrito-año

# %%
gold_sem = (silver_casos.groupby(["ubigeo_h", "ano", "semana"]).size().rename("casos").reset_index())
gold_sem["ano"] = gold_sem["ano"].astype(int); gold_sem["semana"] = gold_sem["semana"].astype(int)
gold_sem.to_parquet(DIRS["gold"] / "gold_distrito_semana.parquet", index=False)

gold_anio = (silver_pob[["ubigeo_h", "ano", "poblacion", "poblacion_valida"]]
             .merge(gold_sem.groupby(["ubigeo_h", "ano"]).agg(casos=("casos", "sum"), semanas_con_casos=("semana", "nunique")).reset_index(),
                    on=["ubigeo_h", "ano"], how="left"))
gold_anio[["casos", "semanas_con_casos"]] = gold_anio[["casos", "semanas_con_casos"]].fillna(0).astype(int)
gold_anio["n_semanas"] = gold_anio["ano"].map(N_SEMANAS)
gold_anio["incidencia"] = np.where(gold_anio["poblacion_valida"], 1e5 * gold_anio["casos"] / gold_anio["poblacion"], np.nan)
gold_anio.to_parquet(DIRS["gold"] / "gold_distrito_anio.parquet", index=False)
print(gold_anio.shape)
gold_anio.groupby("ano").agg(casos=("casos", "sum"), distritos_con_casos=("casos", lambda x: (x > 0).sum()),
                             incidencia_mediana_con_casos=("incidencia", lambda x: x[x > 0].median())).T.round(1)

# %% [markdown]
# ### 3.2 Matrices de pesos espaciales W
# * **Principal:** contigüidad tipo *Queen*, estandarizada por filas. Las islas (sin vecinos) reciben sus *k* vecinos más cercanos.
# * **Sensibilidad:** *k* = 6 vecinos más cercanos con distancia de gran círculo (haversine), sin tratar grados como kilómetros (sección 2.2.4).

# %%
ORDEN = list(silver_geo["ubigeo_h"])
IDX = {u: i for i, u in enumerate(ORDEN)}
w_queen = libpysal.weights.Queen.from_dataframe(silver_geo, ids=ORDEN, use_index=False)
coords_rad = np.radians(silver_geo[["lat", "lon"]].values)
tree = BallTree(coords_rad, metric="haversine")
_, knn_idx = tree.query(coords_rad, k=KNN_K + 1)
neigh_knn = {ORDEN[i]: [ORDEN[j] for j in row[1:]] for i, row in enumerate(knn_idx)}
neigh_q = {k: list(v) for k, v in w_queen.neighbors.items()}
islas = [k for k, v in neigh_q.items() if len(v) == 0]
for k in islas:
    neigh_q[k] = neigh_knn[k]

def matriz_w(neigh):
    W = np.zeros((len(ORDEN), len(ORDEN)))
    for k, vs in neigh.items():
        for v in vs:
            W[IDX[k], IDX[v]] = 1.0
    return W / W.sum(1, keepdims=True)

W_MATS = {"queen": matriz_w(neigh_q), "knn": matriz_w(neigh_knn)}
print(f"Queen: media de vecinos {np.mean([len(v) for v in neigh_q.values()]):.2f}, islas reasignadas a kNN: {len(islas)}")

# %% [markdown]
# ### 3.3 Construcción de atributos con corte temporal (sin fuga de información)
#
# Para cada corte *t*, **toda** la información proviene de los años ≤ *t*. La variable de contraste (incidencia de *t* + 1) se guarda en una tabla separada (`gold_resultados`) y nunca entra a la representación.
#
# | Atributo | Definición operacional (Tabla 6) | Componente |
# |---|---|---|
# | `log_inc` | log(1 + I(d,t)), I = 100 000 × casos / población | R1 – magnitud |
# | `persist_t` | proporción de semanas epidemiológicas de *t* con ≥ 1 caso | Temporal |
# | `persist_win` | proporción de semanas con ≥ 1 caso en la ventana [t − 4, t] | Temporal |
# | `conc_win` | Σ_años(máximo de casos en w semanas consecutivas) / Σ casos de la ventana | Temporal |
# | `var_interanual` | MAD de log(1 + I) en la ventana retrospectiva | Temporal |
# | `wlag_log_inc` | Σ_j w_ij · log(1 + I(j,t)) | Espacial |
# | `wlag_persist_win` | Σ_j w_ij · persist_win(j,t) | Espacial |
#
# **Elegibilidad del corte *t*:** distrito armonizado con población válida en toda la ventana y con al menos un caso notificado en [t − 4, t]. Los distritos sin notificación en la ventana se reportan como **"sin información suficiente"** en los mapas (no se equipara ausencia de filas con incidencia nula).

# %%
# Cubo denso distrito × año × semana (solo distritos con al menos un caso en todo el periodo)
DIST_CASOS = sorted(gold_sem["ubigeo_h"].unique())
DI = {u: i for i, u in enumerate(DIST_CASOS)}
CUBO = np.zeros((len(DIST_CASOS), ULTIMO_ANIO - PRIMER_ANIO + 1, 53), dtype=np.float32)
CUBO[gold_sem["ubigeo_h"].map(DI).values, gold_sem["ano"].values - PRIMER_ANIO, gold_sem["semana"].values - 1] = gold_sem["casos"].values

POB = silver_pob.pivot(index="ubigeo_h", columns="ano", values="poblacion").reindex(ORDEN)
VALIDA = silver_pob.pivot(index="ubigeo_h", columns="ano", values="poblacion_valida").reindex(ORDEN).fillna(False)

def conc_estacional(sem, w):
    """Máximo de casos en w semanas consecutivas dentro del año (sin envolver el cambio de año)."""
    c = np.cumsum(np.pad(sem, (1, 0)))
    return (c[w:] - c[:-w]).max()

def construir_atributos(t, cubo=None, w_season=8, w_key="queen"):
    """Atributos del corte t. Solo usa años <= t del cubo de casos (corte explícito)."""
    cubo = CUBO if cubo is None else cubo
    años = list(range(t - W_YEARS + 1, t + 1))
    sub = cubo[:, [a - PRIMER_ANIO for a in años], :]           # <- corte temporal: nada posterior a t
    n_sem = np.array([N_SEMANAS[a] for a in años])
    casos_anio = sub.sum(2)                                      # (d, W)
    df = pd.DataFrame(index=ORDEN)
    pobw = POB.loc[DIST_CASOS, años].values
    inc = 1e5 * casos_anio / pobw
    loginc = np.log1p(inc)
    sem_pos = (sub > 0).sum(2)
    tmp = pd.DataFrame(index=DIST_CASOS)
    tmp["casos_t"] = casos_anio[:, -1]
    tmp["casos_win"] = casos_anio.sum(1)
    tmp["log_inc"] = loginc[:, -1]
    tmp["persist_t"] = sem_pos[:, -1] / n_sem[-1]
    tmp["persist_win"] = sem_pos.sum(1) / n_sem.sum()
    picos = np.array([[conc_estacional(sub[i, j, :n_sem[j]], w_season) for j in range(len(años))] for i in range(len(DIST_CASOS))])
    with np.errstate(invalid="ignore", divide="ignore"):
        tmp["conc_win"] = picos.sum(1) / casos_anio.sum(1)
    tmp["var_interanual"] = np.median(np.abs(loginc - np.median(loginc, 1, keepdims=True)), 1)
    tmp["semana_pico"] = sub.sum(1).argmax(1) + 1
    df = df.join(tmp)
    df[["casos_t", "casos_win", "log_inc", "persist_t", "persist_win"]] = df[["casos_t", "casos_win", "log_inc", "persist_t", "persist_win"]].fillna(0)
    # distritos sin población válida: atributos de magnitud no calculables
    pob_ok = VALIDA[años].all(1)
    df.loc[~pob_ok, ["log_inc", "var_interanual"]] = np.nan
    W = W_MATS[w_key]
    for col in ["log_inc", "persist_win"]:
        v = df[col].values
        m = ~np.isnan(v)
        Wm = W[:, m]
        df[f"wlag_{col}"] = (Wm @ v[m]) / np.where(Wm.sum(1) > 0, Wm.sum(1), np.nan)
    df["elegible"] = pob_ok & (df["casos_win"] > 0)
    df["corte"] = t
    return df.rename_axis("ubigeo_h").reset_index()

def construir_resultado(t):
    """Variable reservada de contraste: incidencia de t + 1 (nunca entra a la representación)."""
    if t + 1 > ULTIMO_ANIO:
        return None
    r = gold_anio.loc[gold_anio.ano == t + 1, ["ubigeo_h", "casos", "incidencia"]].rename(columns={"casos": "casos_t1", "incidencia": "inc_t1"})
    r["log_inc_t1"] = np.log1p(r["inc_t1"])
    r["corte"] = t
    return r

FEATS_R1 = ["log_inc"]
FEATS_T = ["persist_t", "persist_win", "conc_win", "var_interanual"]
FEATS_S = ["wlag_log_inc", "wlag_persist_win"]
print("Funciones de atributos listas.")
