# %% [markdown]
# ---
# ## 4. Fase de desarrollo (cortes 2015–2020): diseño y verificación de la representación (OE2 · E2 · HE2)
# ### 4.1 Ventana estacional *w* y tratamiento del cambio de año
#
# La ventana *w* se fija **solo con datos de desarrollo**: se elige el valor de la rejilla cuyo atributo `conc_win` es **menos redundante** (menor |ρ| de Spearman máxima) con los demás atributos. Además se verifica dónde caen los picos: si la temporada se concentra lejos del cambio de año, la ventana dentro del año calendario es admisible.

# %%
red_w = []
for w in W_SEASON_GRID:
    dev = pd.concat([construir_atributos(t, w_season=w) for t in DEV_CUTS])
    dev = dev[dev.elegible]
    otros = FEATS_R1 + [f for f in FEATS_T if f != "conc_win"] + FEATS_S
    rho = dev[otros + ["conc_win"]].corr("spearman")["conc_win"].drop("conc_win").abs()
    red_w.append(dict(w=w, max_abs_rho=rho.max(), atributo_mas_correlado=rho.idxmax(), mediana_conc=dev.conc_win.median()))
red_w = pd.DataFrame(red_w)
W_SEASON = int(red_w.loc[red_w.max_abs_rho.idxmin(), "w"])
PROTOCOLO["w_season"] = W_SEASON
print("Ventana estacional fijada en desarrollo: w =", W_SEASON, "semanas")
red_w

# %%
casos_sem_dev = gold_sem[gold_sem.ano.between(min(DEV_CUTS) - W_YEARS + 1, max(DEV_CUTS))].groupby("semana")["casos"].sum()
fig, ax = plt.subplots(figsize=(9, 3))
ax.bar(casos_sem_dev.index, casos_sem_dev.values / casos_sem_dev.sum(), color=PALETA[0], width=0.8)
ax.set_title("Distribución de casos por semana epidemiológica (años de desarrollo)")
ax.set_xlabel("semana epidemiológica"); ax.set_ylabel("proporción de casos")
share_borde = casos_sem_dev.loc[list(range(45, 54)) + list(range(1, 5))].sum() / casos_sem_dev.sum()
ax.text(0.99, 0.9, f"Casos en semanas 45–4 (cambio de año): {share_borde:.1%}", transform=ax.transAxes, ha="right", color=TXT2)
guardar_fig(fig, "E2_estacionalidad_desarrollo")

# %% [markdown]
# ### 4.2 Matriz de atributos por corte y tabla separada de resultados reservados

# %%
FEAT = {t: construir_atributos(t, w_season=W_SEASON) for t in ALL_CUTS}
RES = {t: construir_resultado(t) for t in ALL_CUTS}
gold_features = pd.concat(FEAT.values(), ignore_index=True)
gold_resultados = pd.concat([r for r in RES.values() if r is not None], ignore_index=True)
gold_features.to_parquet(DIRS["gold"] / "gold_features_por_corte.parquet", index=False)
gold_resultados.to_parquet(DIRS["gold"] / "gold_resultados_reservados.parquet", index=False)
pd.DataFrame({t: dict(elegibles=int(FEAT[t].elegible.sum()),
                      fase="desarrollo" if t in DEV_CUTS else "selección" if t in SEL_CUTS else "prueba",
                      año_resultado=t + 1) for t in ALL_CUTS}).T

# %% [markdown]
# ### 4.3 Control de redundancia (|r| < 0.90) con datos de desarrollo

# %%
ORDEN_PRIORIDAD = FEATS_R1 + FEATS_T + FEATS_S
DEV_POOL = gold_features[gold_features.corte.isin(DEV_CUTS) & gold_features.elegible]
corr_dev = DEV_POOL[ORDEN_PRIORIDAD].corr()
retenidos = []
for f in ORDEN_PRIORIDAD:
    if all(abs(corr_dev.loc[f, g]) < CORR_MAX for g in retenidos):
        retenidos.append(f)
descartados = [f for f in ORDEN_PRIORIDAD if f not in retenidos]
T_OK = [f for f in FEATS_T if f in retenidos]
S_OK = [f for f in FEATS_S if f in retenidos]
REPS = {"R1": FEATS_R1, "R2": FEATS_R1 + T_OK, "R3": FEATS_R1 + S_OK, "R4": FEATS_R1 + T_OK + S_OK}
PROTOCOLO["representaciones"] = REPS
print("Retenidos:", retenidos, "| descartados por redundancia:", descartados)
for k, v in REPS.items():
    print(f"  {k}: {v}")

fig, ax = plt.subplots(figsize=(6.2, 5))
im = ax.imshow(corr_dev.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(ORDEN_PRIORIDAD)), ORDEN_PRIORIDAD, rotation=45, ha="right"); ax.set_yticks(range(len(ORDEN_PRIORIDAD)), ORDEN_PRIORIDAD)
for i in range(len(ORDEN_PRIORIDAD)):
    for j in range(len(ORDEN_PRIORIDAD)):
        ax.text(j, i, f"{corr_dev.values[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if abs(corr_dev.values[i, j]) > 0.6 else "#191919")
ax.grid(False); ax.set_title("Correlaciones de Pearson (desarrollo)")
fig.colorbar(im, ax=ax, shrink=0.8)
guardar_fig(fig, "E2_matriz_correlaciones")

# %% [markdown]
# ### 4.4 Escalamiento ajustado solo con desarrollo y espacio de evaluación común
# * Cada representación tiene su escalador (estándar en el análisis principal; robusto como sensibilidad), ajustado con las filas elegibles de los cortes de desarrollo.
# * **Espacio común de evaluación** (sección 2.2.10): R4 con escalamiento estándar de desarrollo; Silhouette y Davies-Bouldin de **todas** las configuraciones se calculan ahí, con distancia euclidiana fija.

# %%
SCALERS = {}
for kind, cls in [("standard", StandardScaler), ("robust", RobustScaler)]:
    for r, feats in REPS.items():
        SCALERS[(r, kind)] = cls().fit(DEV_POOL[feats].values)
SCALER_FIT_ROWS = set(DEV_POOL.corte.unique())
COMUN = ("R4", "standard")

def matriz(F, rep, kind="standard"):
    return SCALERS[(rep, kind)].transform(F[REPS[rep]].values)

# %% [markdown]
# ### 4.5 Pruebas automáticas de fuga de información (E2)

# %%
def prueba_truncamiento(t):
    """Borrar o perturbar todos los datos posteriores a t no debe alterar los atributos del corte t."""
    base = construir_atributos(t, w_season=W_SEASON)
    c1 = CUBO.copy(); c1[:, t + 1 - PRIMER_ANIO:, :] = 0
    c2 = CUBO.copy(); c2[:, t + 1 - PRIMER_ANIO:, :] = rng_global.poisson(50, c2[:, t + 1 - PRIMER_ANIO:, :].shape)
    cols = ORDEN_PRIORIDAD + ["elegible"]
    a = base[cols].fillna(-999); b = construir_atributos(t, cubo=c1, w_season=W_SEASON)[cols].fillna(-999)
    c = construir_atributos(t, cubo=c2, w_season=W_SEASON)[cols].fillna(-999)
    return bool(np.allclose(a.astype(float), b.astype(float)) and np.allclose(a.astype(float), c.astype(float)))

pruebas = []
for t in [2016, 2020, 2021, 2022, 2023]:
    pruebas.append(dict(prueba=f"Truncamiento/perturbación de años > {t}", resultado=prueba_truncamiento(t)))
pruebas.append(dict(prueba="Resultado t+1 ausente de la representación",
                    resultado=not any(c.endswith("_t1") for r in REPS.values() for c in r)))
pruebas.append(dict(prueba="Escaladores ajustados solo con cortes de desarrollo", resultado=SCALER_FIT_ROWS <= set(DEV_CUTS)))
max_r = max(abs(corr_dev.loc[a, b]) for a in retenidos for b in retenidos if a != b)
pruebas.append(dict(prueba=f"|r| máximo entre retenidos = {max_r:.3f} < {CORR_MAX}", resultado=max_r < CORR_MAX))
pruebas = pd.DataFrame(pruebas)
HE2 = dict(sin_fuga=bool(pruebas.resultado.iloc[:-1].all()), sin_redundancia=bool(max_r < CORR_MAX), max_abs_r=max_r)
HE2["cumple"] = HE2["sin_fuga"] and HE2["sin_redundancia"]
pruebas

# %% [markdown]
# ---
# ## 5. Diseño factorial 4 × 3 y búsqueda de hiperparámetros (OE3 · E3)
# ### 5.1 Algoritmos, rejillas con presupuesto común (12 por combinación) y métricas
#
# Las rejillas se definen **con datos de desarrollo**: para DBSCAN, el radio ε se toma de cuantiles de la distancia al *k*-ésimo vecino en cada corte de desarrollo.

# %%
def ajustar(alg, hp, X, seed=SEED):
    if alg == "KMeans":
        return KMeans(n_clusters=hp["k"], n_init=N_INIT_KMEANS, random_state=seed).fit(X).labels_
    if alg == "DBSCAN":
        return DBSCAN(eps=hp["eps"], min_samples=hp["min_samples"]).fit_predict(X)
    if alg == "HDBSCAN":
        ms = hp["min_samples"]
        if hdbscan_lib is not None:
            return hdbscan_lib.HDBSCAN(min_cluster_size=hp["min_cluster_size"], min_samples=ms,
                                       cluster_selection_method="eom", core_dist_n_jobs=1).fit_predict(X)
        return SkHDBSCAN(min_cluster_size=hp["min_cluster_size"], min_samples=ms).fit_predict(X)
    raise ValueError(alg)

def rejilla(rep):
    g = {"KMeans": [{"k": k} for k in range(2, 2 + BUDGET)]}
    db = []
    QS = [0.35, 0.50, 0.65, 0.80]
    for ms in [5, 10, 20]:
        qs = []
        for t in DEV_CUTS:
            X = matriz(FEAT[t][FEAT[t].elegible], rep)
            d = NearestNeighbors(n_neighbors=ms).fit(X).kneighbors(X)[0][:, -1]
            qs.append(np.quantile(d, QS))
        for q, e in zip(QS, np.mean(qs, 0)):
            db.append({"min_samples": ms, "eps": float(max(e, 1e-3)), "q": q})
    g["DBSCAN"] = db
    g["HDBSCAN"] = [{"min_cluster_size": m, "min_samples": s} for m in [5, 10, 15, 25, 40, 60] for s in [1, 5]]
    assert all(len(v) == BUDGET for v in g.values())
    return g

GRIDS = {r: rejilla(r) for r in REPS}
ALGS = ["KMeans", "DBSCAN", "HDBSCAN"]
CONFIGS = [(r, a, i, hp) for r in REPS for a in ALGS for i, hp in enumerate(GRIDS[r][a])]
print(f"{len(CONFIGS)} configuraciones = 4 representaciones × 3 algoritmos × {BUDGET} hiperparámetros")
pd.DataFrame(GRIDS["R4"]["DBSCAN"]).round(3).T

# %% [markdown]
# **Calibración formativa de las rejillas (solo cortes de desarrollo, sin resultados t + 1).** Verifica que cada rejilla recorra soluciones no degeneradas antes de pasar a selección.

# %%
calib = []
for (r, a, i, hp) in CONFIGS:
    for t in DEV_CUTS[1::2]:
        lab = ajustar(a, hp, matriz(FEAT[t][FEAT[t].elegible], r))
        nn = lab != -1
        calib.append(dict(rep=r, alg=a, hp_id=i, cobertura=nn.mean(), n_grupos=len(set(lab[nn]))))
calib = pd.DataFrame(calib).groupby(["rep", "alg", "hp_id"]).mean().reset_index()
calib["no_degenerada"] = (calib.cobertura >= MIN_COBERTURA) & calib.n_grupos.between(MIN_GRUPOS, MAX_GRUPOS)
calib.groupby(["rep", "alg"]).agg(cobertura_min=("cobertura", "min"), cobertura_max=("cobertura", "max"),
                                  grupos_min=("n_grupos", "min"), grupos_max=("n_grupos", "max"),
                                  hp_no_degenerados=("no_degenerada", "sum")).round(2)

# %%
def boot_sets(t, n):
    """Réplicas bootstrap por distrito (fijas por corte => comparaciones pareadas entre configuraciones)."""
    r = np.random.default_rng([SEED, t])
    nt = int(FEAT[t].elegible.sum())
    return [r.integers(0, nt, nt) for _ in range(n)]

BOOT = {t: boot_sets(t, N_BOOT) for t in SEL_CUTS + TEST_CUTS}

def eps2_kw(y, g):
    """Tamaño del efecto ε² de Kruskal-Wallis = H / (n − 1)."""
    grupos = [y[g == c] for c in np.unique(g)]
    grupos = [x for x in grupos if len(x)]
    if len(grupos) < 2 or np.ptp(y) == 0:
        return 0.0
    H = stats.kruskal(*grupos).statistic
    return float(H / (len(y) - 1))

def grupos_cuantiles(x, k):
    """Referencia: k grupos por cuantiles de la incidencia previa (empates resueltos por orden)."""
    return pd.qcut(pd.Series(x).rank(method="first"), k, labels=False).values

def jaccard_por_grupo(ref, lb):
    """Máximo Jaccard de cada grupo de referencia con algún grupo de la réplica (Hennig, 2007)."""
    out = {}
    cl_b = [c for c in np.unique(lb) if c != -1]
    for c in np.unique(ref):
        if c == -1:
            continue
        A = ref == c
        best = 0.0
        for cb in cl_b:
            B = lb == cb
            inter = np.sum(A & B)
            if inter:
                best = max(best, inter / np.sum(A | B))
        out[c] = best
    return out

def conjuntos(t, n, seed=SEED):
    if seed == SEED and t in BOOT and n <= len(BOOT[t]):
        return BOOT[t][:n]
    r = np.random.default_rng([seed, t]); nt = int(FEAT[t].elegible.sum())
    return [r.integers(0, nt, nt) for _ in range(n)]

def evaluar(rep, alg, hp, t, n_boot, kind="standard", F=None, seed=SEED, guardar_labels=False):
    F = FEAT[t] if F is None else F
    mask = F.elegible.values
    E = F[mask].reset_index(drop=True)
    X = SCALERS[(rep, kind)].transform(E[REPS[rep]].values)
    Xc = SCALERS[COMUN].transform(E[REPS["R4"]].values)
    res = RES.get(t)
    y = E[["ubigeo_h"]].merge(res, on="ubigeo_h", how="left")["log_inc_t1"].values if res is not None else None
    tracemalloc.start(); t0 = time.perf_counter()
    lab = ajustar(alg, hp, X, seed)
    dt_s = time.perf_counter() - t0; mem = tracemalloc.get_traced_memory()[1] / 2**20; tracemalloc.stop()
    clus = [c for c in np.unique(lab) if c != -1]
    nn = lab != -1
    m = dict(rep=rep, alg=alg, hp_id=None, hp=json.dumps(hp), corte=t, n=len(lab), n_grupos=len(clus),
             ruido=float(np.mean(~nn)), cobertura=float(np.mean(nn)),
             max_share=float(max([np.mean(lab[nn] == c) for c in clus], default=1.0)), tiempo_s=dt_s, memoria_mb=mem)
    ok = len(clus) >= 2 and nn.sum() > len(clus)
    m["silhouette_comun"] = float(silhouette_score(Xc[nn], lab[nn])) if ok else np.nan
    m["davies_bouldin_comun"] = float(davies_bouldin_score(Xc[nn], lab[nn])) if ok else np.nan
    m["silhouette_nativo"] = float(silhouette_score(X[nn], lab[nn])) if ok and len(np.unique(X[nn], axis=0)) > len(clus) else np.nan
    # Estabilidad por remuestreo (réplicas sobre distritos únicos de cada muestra bootstrap)
    aris, jacs = [], {c: [] for c in clus}
    SETS = conjuntos(t, n_boot, seed)
    for b, idx in enumerate(SETS):
        u = np.unique(idx)
        lb = ajustar(alg, hp, X[u], seed + b + 1)
        aris.append(adjusted_rand_score(lab[u], lb))
        for c, v in jaccard_por_grupo(lab[u], lb).items():
            jacs[c].append(v)
    aris = np.array(aris)
    jm = {c: float(np.mean(v)) for c, v in jacs.items() if v}
    m.update(ari_boot=float(aris.mean()), ari_lo=float(np.quantile(aris, .025)), ari_hi=float(np.quantile(aris, .975)),
             jaccard_medio=float(np.mean(list(jm.values()))) if jm else np.nan,
             grupos_estables=float(np.mean([v >= UMBRAL_JACCARD for v in jm.values()])) if jm else np.nan)
    # Coherencia epidemiológica con el resultado reservado t+1 (unidades no-ruido)
    e2r = g2r = np.full(n_boot, np.nan)
    if y is not None and ok:
        yy, ll, xprev = y[nn], lab[nn], E["log_inc"].values[nn]
        base = grupos_cuantiles(xprev, len(clus))
        m["eps2_perfil"], m["eps2_base"] = eps2_kw(yy, ll), eps2_kw(yy, base)
        m["ganancia_eps2"] = m["eps2_perfil"] - m["eps2_base"]
        idx_nn = np.where(nn)[0]; pos = {v: i for i, v in enumerate(idx_nn)}
        e2r, g2r = [], []
        for idx in SETS:
            s_ = np.array([pos[i] for i in idx if i in pos])
            e_p, e_b = eps2_kw(yy[s_], ll[s_]), eps2_kw(yy[s_], base[s_])
            e2r.append(e_p); g2r.append(e_p - e_b)
        e2r, g2r = np.array(e2r), np.array(g2r)
        m.update(eps2_lo=float(np.quantile(e2r, .025)), eps2_hi=float(np.quantile(e2r, .975)),
                 ganancia_lo=float(np.quantile(g2r, .025)), ganancia_hi=float(np.quantile(g2r, .975)))
    else:
        m.update(eps2_perfil=np.nan, eps2_base=np.nan, ganancia_eps2=np.nan)
    extra = dict(aris=aris, eps2_reps=e2r, gain_reps=g2r)
    if guardar_labels:
        extra["labels"] = pd.Series(lab, index=E["ubigeo_h"].values)
    return m, extra

m_, _ = evaluar("R4", "KMeans", {"k": 4}, SEL_CUTS[0], 5)
print("Prueba de la función de evaluación:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m_.items()})

# %% [markdown]
# ### 5.2 Búsqueda con presupuesto común en los cortes de selección (2021→2022, 2022→2023)
# Cada una de las 144 configuraciones se evalúa en ambos cortes con `N_BOOT_SEARCH` réplicas (cribado). Se conservan **todas** las configuraciones, incluidas las fallidas y degeneradas.

# %%
def correr(cfg, t, n_boot):
    r, a, i, hp = cfg
    m, ex = evaluar(r, a, hp, t, n_boot)
    m["hp_id"] = i
    return m

t0 = time.time()
busqueda = Parallel(n_jobs=-1, batch_size=4)(delayed(correr)(cfg, t, N_BOOT_SEARCH) for cfg in CONFIGS for t in SEL_CUTS)
busqueda = pd.DataFrame(busqueda)
busqueda.to_csv(DIRS["tab"] / "E3_busqueda_todas_las_configuraciones.csv", index=False)
print(f"Búsqueda: {len(busqueda)} evaluaciones en {time.time() - t0:.0f}s")

def filtro_eps(df):
    return ((df.cobertura >= MIN_COBERTURA) & df.n_grupos.between(MIN_GRUPOS, MAX_GRUPOS) &
            (df.max_share <= MAX_SHARE_GRUPO) & df.silhouette_comun.notna())

busqueda["pasa_filtro"] = filtro_eps(busqueda)
METRICAS = list(CRITERIOS) + ["n_grupos", "ruido", "eps2_perfil", "eps2_base", "silhouette_nativo", "memoria_mb", "grupos_estables"]
agg = (busqueda.groupby(["rep", "alg", "hp_id", "hp"]).agg({**{k: "mean" for k in METRICAS}, "pasa_filtro": "all"}).reset_index())
print(f"Configuraciones que superan el filtro ε en ambos cortes: {agg.pasa_filtro.sum()} de {len(agg)}")
agg.groupby(["rep", "alg"]).pasa_filtro.sum().unstack()

# %% [markdown]
# ### 5.3 TOPSIS y frontera de Pareto (definiciones)

# %%
def topsis(df, criterios=CRITERIOS, pesos=None):
    cols = list(criterios)
    M = df[cols].values.astype(float)
    w = np.array([criterios[c][1] for c in cols]) if pesos is None else np.asarray(pesos, float)
    w = w / w.sum()
    N = M / np.sqrt((M ** 2).sum(0, keepdims=True)).clip(1e-12)
    V = N * w
    sentido = np.array([criterios[c][0] == "max" for c in cols])
    ideal = np.where(sentido, V.max(0), V.min(0)); anti = np.where(sentido, V.min(0), V.max(0))
    dp = np.sqrt(((V - ideal) ** 2).sum(1)); dm = np.sqrt(((V - anti) ** 2).sum(1))
    return dm / (dp + dm).clip(1e-12)

def no_dominadas(df, criterios=CRITERIOS):
    M = np.column_stack([df[c].values * (1 if s == "max" else -1) for c, (s, _) in criterios.items()])
    nd = np.ones(len(M), bool)
    for i in range(len(M)):
        dom = np.all(M >= M[i], 1) & np.any(M > M[i], 1)
        nd[i] = not dom.any()
    return nd

# Selección del hiperparámetro de cada combinación (TOPSIS sobre las configuraciones válidas de esa combinación)
validas = agg[agg.pasa_filtro].copy()
validas["topsis_intra"] = validas.groupby(["rep", "alg"], group_keys=False).apply(lambda d: pd.Series(topsis(d), index=d.index))
elegidas = validas.loc[validas.groupby(["rep", "alg"]).topsis_intra.idxmax()].sort_values(["rep", "alg"])
combos_fallidas = sorted(set(product(REPS, ALGS)) - set(zip(elegidas.rep, elegidas.alg)))
print("Combinaciones sin ninguna configuración válida (fallidas):", combos_fallidas or "ninguna")
elegidas[["rep", "alg", "hp", "n_grupos", "cobertura", "silhouette_comun", "ari_boot", "jaccard_medio", "ganancia_eps2", "topsis_intra"]].round(3)

# %% [markdown]
# ### 5.4 Reevaluación de los finalistas con 200 réplicas bootstrap

# %%
FINALISTAS = [(r.rep, r.alg, int(r.hp_id), json.loads(r.hp)) for r in elegidas.itertuples()]
t0 = time.time()
fin_out = Parallel(n_jobs=-1)(delayed(evaluar)(r, a, hp, t, N_BOOT) for (r, a, i, hp) in FINALISTAS for t in SEL_CUTS)
EXTRA_SEL = {}
rows = []
for ((r, a, i, hp), t), (m, ex) in zip([(f, t) for f in FINALISTAS for t in SEL_CUTS], fin_out):
    m["hp_id"] = i; rows.append(m); EXTRA_SEL[(r, a, t)] = ex
fin_sel = pd.DataFrame(rows)
fin_sel.to_csv(DIRS["tab"] / "E3_finalistas_seleccion_por_corte.csv", index=False)
print(f"Finalistas reevaluados en {time.time() - t0:.0f}s")
cols_ver = ["rep", "alg", "corte", "n_grupos", "cobertura", "silhouette_comun", "davies_bouldin_comun",
            "ari_boot", "ari_lo", "ari_hi", "jaccard_medio", "eps2_perfil", "eps2_base", "ganancia_eps2", "ganancia_lo", "ganancia_hi", "tiempo_s", "memoria_mb"]
fin_sel[cols_ver].round(3)

# %% [markdown]
# ---
# ## 6. Selección multicriterio (E3 · HE3): filtro → Pareto → TOPSIS → sensibilidad a pesos

# %%
fin = fin_sel.groupby(["rep", "alg", "hp_id", "hp"])[list(CRITERIOS) + ["n_grupos", "ruido", "eps2_perfil", "eps2_base", "memoria_mb"]].mean().reset_index()
fin["pareto"] = no_dominadas(fin)
fin["topsis"] = topsis(fin)
fin["rank_topsis"] = fin.topsis.rank(ascending=False).astype(int)
fin = fin.sort_values("rank_topsis")
ELEGIDA = fin[fin.pareto].iloc[0]
CFG_ELEGIDA = (ELEGIDA.rep, ELEGIDA.alg, int(ELEGIDA.hp_id), json.loads(ELEGIDA.hp))
nd_todas = no_dominadas(agg[agg.pasa_filtro])
HE3 = dict(no_dominadas_finalistas=int(fin.pareto.sum()), no_dominadas_todas=int(nd_todas.sum()))
HE3["cumple"] = HE3["no_dominadas_finalistas"] >= 2
fin.to_csv(DIRS["tab"] / "E3_finalistas_pareto_topsis.csv", index=False)
print("Configuración elegida:", CFG_ELEGIDA)
print("HE3:", HE3)
fin[["rank_topsis", "rep", "alg", "hp", "pareto", "topsis"] + list(CRITERIOS)].round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
marc = {"KMeans": "o", "DBSCAN": "s", "HDBSCAN": "^"}
colr = {r: PALETA[i] for i, r in enumerate(REPS)}
v = agg[agg.pasa_filtro]
for ax, (xc, yc, xl, yl) in zip(axes, [("ari_boot", "ganancia_eps2", "Estabilidad (ARI bootstrap)", "Ganancia ε² frente a cuantiles"),
                                       ("cobertura", "silhouette_comun", "Cobertura", "Silhouette (espacio común)")]):
    for (r, a), d in v.groupby(["rep", "alg"]):
        ax.scatter(d[xc], d[yc], marker=marc[a], s=22, color=colr[r], alpha=0.35, edgecolor="none")
    for _, f in fin.iterrows():
        ax.scatter(f[xc], f[yc], marker=marc[f.alg], s=95 if f.pareto else 55, color=colr[f.rep],
                   edgecolor="#191919" if f.pareto else "white", linewidth=1.4)
    ax.scatter(ELEGIDA[xc], ELEGIDA[yc], s=260, facecolor="none", edgecolor="#191919", linewidth=1.6)
    ax.annotate("elegida", (ELEGIDA[xc], ELEGIDA[yc]), xytext=(8, 8), textcoords="offset points", fontsize=8.5)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
leg = [mpatches.Patch(color=colr[r], label=r) for r in REPS] + \
      [plt.Line2D([], [], marker=marc[a], ls="", color="#666666", label=a) for a in ALGS] + \
      [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#191919", label="no dominada (finalistas)")]
axes[1].legend(handles=leg, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
fig.suptitle("Configuraciones válidas (puntos tenues) y finalistas por combinación (puntos grandes)", x=0.01, ha="left", weight="bold")
guardar_fig(fig, "E3_frontera_pareto")

# %% [markdown]
# ### 6.1 Sensibilidad del ordenamiento TOPSIS a los pesos

# %%
ESQUEMAS = {
    "protocolo": [CRITERIOS[c][1] for c in CRITERIOS],
    "iguales": [1] * len(CRITERIOS),
    "énfasis estabilidad": [0.05, 0.05, 0.10, 0.30, 0.30, 0.15, 0.05],
    "énfasis coherencia": [0.05, 0.05, 0.10, 0.10, 0.10, 0.55, 0.05],
    "énfasis calidad interna": [0.30, 0.20, 0.10, 0.10, 0.10, 0.15, 0.05],
    "sin costo": [0.10, 0.05, 0.15, 0.15, 0.15, 0.40, 0.0],
}
sens = pd.DataFrame({k: pd.Series(topsis(fin, pesos=w), index=fin.rep + "·" + fin.alg).rank(ascending=False).astype(int)
                     for k, w in ESQUEMAS.items()})
dir_w = rng_global.dirichlet(np.ones(len(CRITERIOS)), 2000)
tops = pd.Series([(fin.rep + "·" + fin.alg).iloc[np.argmax(topsis(fin, pesos=w))] for w in dir_w]).value_counts(normalize=True)
sens["% primero (Dirichlet, 2000 pesos)"] = (100 * tops).reindex(sens.index).fillna(0).round(1)
ROBUSTEZ_ORDEN = float(tops.get(f"{ELEGIDA.rep}·{ELEGIDA.alg}", 0))
print(f"La configuración elegida ocupa el primer lugar en el {ROBUSTEZ_ORDEN:.1%} de los vectores de pesos aleatorios.")
sens.sort_values("protocolo")

# %% [markdown]
# ### 6.2 Sensibilidad de la selección al umbral mínimo de cobertura (restricción ε)
# El borrador no fija el umbral numérico; se usa 0.50 ("casi todas las unidades a ruido" = más de la mitad). Aquí se repite la regla completa (filtro → TOPSIS intra-combinación → Pareto → TOPSIS) con otros umbrales, usando la tabla de búsqueda (sin réplicas adicionales).

# %%
def regla_seleccion(min_cob):
    m = (busqueda.cobertura >= min_cob) & busqueda.n_grupos.between(MIN_GRUPOS, MAX_GRUPOS) & \
        (busqueda.max_share <= MAX_SHARE_GRUPO) & busqueda.silhouette_comun.notna()
    ok = busqueda.assign(p=m).groupby(["rep", "alg", "hp_id"]).p.all()
    v = agg.set_index(["rep", "alg", "hp_id"]).loc[ok[ok].index].reset_index()
    if v.empty:
        return dict(umbral=min_cob, elegida="ninguna")
    v["ti"] = v.groupby(["rep", "alg"], group_keys=False).apply(lambda d: pd.Series(topsis(d), index=d.index))
    e = v.loc[v.groupby(["rep", "alg"]).ti.idxmax()].copy()
    e["nd"] = no_dominadas(e); e["tp"] = topsis(e)
    g = e[e.nd].sort_values("tp", ascending=False).iloc[0]
    return dict(umbral=min_cob, combinaciones_validas=len(e), elegida=f"{g.rep}·{g.alg} {g.hp}", no_dominadas=int(e.nd.sum()))

pd.DataFrame([regla_seleccion(u) for u in [0.40, 0.50, 0.60, 0.70, 0.80]])

# %% [markdown]
# ### 6.3 Estabilidad entre cortes de selección (descriptiva)
# ARI entre la partición de 2021 y la de 2022 sobre los distritos comunes. Un cambio puede reflejar dinámica epidemiológica real; no se usa como criterio de selección.

# %%
lab_cache = {}
def etiquetas(cfg, t, kind="standard", F=None):
    r, a, i, hp = cfg
    key = (r, a, i, t, kind, None if F is None else id(F))
    if key not in lab_cache:
        lab_cache[key] = evaluar(r, a, hp, t, 1, kind=kind, F=F, guardar_labels=True)[1]["labels"]
    return lab_cache[key]

entre = []
for cfg in FINALISTAS:
    l1, l2 = etiquetas(cfg, SEL_CUTS[0]), etiquetas(cfg, SEL_CUTS[1])
    comunes = l1.index.intersection(l2.index)
    entre.append(dict(rep=cfg[0], alg=cfg[1], distritos_comunes=len(comunes),
                      ari_entre_cortes=adjusted_rand_score(l1[comunes], l2[comunes])))
pd.DataFrame(entre).pivot(index="rep", columns="alg", values="ari_entre_cortes").round(3)

# %% [markdown]
# ### 6.4 Congelamiento del protocolo (antes de la prueba final)

# %%
PROTOCOLO.update(
    finalistas=[dict(rep=r, alg=a, hp_id=i, hp=hp) for r, a, i, hp in FINALISTAS],
    elegida=dict(rep=CFG_ELEGIDA[0], alg=CFG_ELEGIDA[1], hp=CFG_ELEGIDA[3]),
    atributos_retenidos=retenidos, atributos_descartados=descartados, fuente_poblacion=FUENTE_POB,
    sha256_fuente=SHA_RAW, huella_silver=HUELLA_SILVER, hdbscan=HDBSCAN_IMPL,
    congelado=dt.datetime.now().isoformat(timespec="seconds"))
prot_txt = json.dumps(PROTOCOLO, indent=1, ensure_ascii=False, default=str)
HASH_PROTOCOLO = hashlib.sha256(prot_txt.encode()).hexdigest()
(DIRS["prot"] / "protocolo_congelado.json").write_text(prot_txt, encoding="utf-8")
print("Protocolo congelado. SHA-256:", HASH_PROTOCOLO)

# %% [markdown]
# ---
# ## 7. Ablación y sensibilidad en el periodo de selección (OE4 · E4 · HE4)
# ### 7.1 Ablación: R2, R3 y R4 frente a R1, con el mismo algoritmo
# Diferencias **pareadas** sobre las mismas réplicas bootstrap: estabilidad (ARI) y coherencia (ε² con la incidencia de t + 1). IC percentil 95 %; valores *p* bootstrap bilaterales con control de la tasa de falsos descubrimientos (Benjamini-Hochberg).

# %%
def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)

def p_boot(d):
    d = d[~np.isnan(d)]
    return float(min(1, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))) if len(d) else np.nan

def ablacion(extra, cortes):
    filas = []
    for a in ALGS:
        for r in ["R2", "R3", "R4"]:
            for t in cortes:
                if (r, a, t) not in extra or ("R1", a, t) not in extra:
                    continue
                for met, key in [("ARI", "aris"), ("ε² t+1", "eps2_reps")]:
                    d = np.asarray(extra[(r, a, t)][key]) - np.asarray(extra[("R1", a, t)][key])
                    if np.all(np.isnan(d)):
                        continue
                    filas.append(dict(alg=a, contraste=f"{r} − R1", corte=t, metrica=met, diferencia=np.nanmean(d),
                                      ic_lo=np.nanquantile(d, .025), ic_hi=np.nanquantile(d, .975), p=p_boot(d)))
    df = pd.DataFrame(filas)
    df["q_fdr"] = bh(df.p.fillna(1))
    df["IC_excluye_0_positivo"] = df.ic_lo > 0
    return df

abl_sel = ablacion(EXTRA_SEL, SEL_CUTS)
abl_sel.to_csv(DIRS["tab"] / "E4_ablacion_seleccion.csv", index=False)
abl_sel.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, met in zip(axes, ["ARI", "ε² t+1"]):
    d = abl_sel[abl_sel.metrica == met].reset_index(drop=True)
    ylab = d.alg + " · " + d.contraste + " · " + d.corte.astype(str)
    for i, row in d.iterrows():
        c = PALETA[ALGS.index(row.alg)]
        ax.plot([row.ic_lo, row.ic_hi], [i, i], color=c, lw=2)
        ax.plot(row.diferencia, i, "o", color=c, ms=6)
    ax.axvline(0, color="#191919", lw=0.8)
    ax.set_yticks(range(len(d)), ylab, fontsize=7.5); ax.set_title(f"Diferencia en {met} (IC 95 %)")
guardar_fig(fig, "E4_ablacion_seleccion")

# %% [markdown]
# ### 7.2 Sensibilidad de la configuración elegida y de su referencia R1
# Factores: escalamiento (estándar / robusto), vecindad (Queen / k = 6 vecinos), semilla, ventana estacional (4 / 8 / 12 semanas) y vecindad de hiperparámetros. Se usan `N_BOOT_SEARCH` réplicas.

# %%
rE, aE, iE, hpE = CFG_ELEGIDA
hp_R1 = next(hp for r, a, i, hp in FINALISTAS if r == "R1" and a == aE) if any(r == "R1" and a == aE for r, a, _, _ in FINALISTAS) else hpE
variantes = []
for t in SEL_CUTS:
    F_knn = construir_atributos(t, w_season=W_SEASON, w_key="knn")
    for etiqueta, kw in [("principal", {}), ("escalador robusto", {"kind": "robust"}), ("vecindad kNN", {"F": F_knn})] + \
                        [(f"ventana w={w}", {"F": construir_atributos(t, w_season=w)}) for w in W_SEASON_GRID if w != W_SEASON] + \
                        [(f"semilla {s}", {"seed": SEED + 1000 * s}) for s in range(1, 4)]:
        for rep, hp in [(rE, hpE), ("R1", hp_R1)]:
            m, _ = evaluar(rep, aE, hp, t, N_BOOT_SEARCH, **kw)
            m["variante"] = etiqueta
            variantes.append(m)
sens_df = pd.DataFrame(variantes)
sens_df.to_csv(DIRS["tab"] / "E4_sensibilidad.csv", index=False)
sens_df.pivot_table(index=["variante"], columns=["rep", "corte"], values=["ari_boot", "ganancia_eps2", "n_grupos"]).round(3)

# %%
curva = agg[(agg.rep == rE) & (agg.alg == aE)].copy()
fig, ax = plt.subplots(figsize=(9, 3.4))
x = np.arange(len(curva))
for j, (c, lab_) in enumerate([("ari_boot", "ARI bootstrap"), ("jaccard_medio", "Jaccard medio"),
                               ("ganancia_eps2", "Ganancia ε²"), ("cobertura", "Cobertura")]):
    ax.plot(x, curva[c], marker="o", ms=4, label=lab_, color=PALETA[j])
ax.axvline(iE, color="#191919", ls="--", lw=0.8); ax.text(iE + 0.1, ax.get_ylim()[1] * 0.95, "elegido", fontsize=8)
ABR = {"min_cluster_size": "mcs", "min_samples": "ms", "eps": "ε", "k": "k"}
ax.set_xticks(x, [", ".join(f"{ABR[k]}={(round(v, 2) if isinstance(v, float) else v)}" for k, v in json.loads(h).items() if k != "q") for h in curva.hp],
              rotation=35, ha="right", fontsize=8)
ax.set_title(f"Sensibilidad a hiperparámetros: {rE} · {aE} (promedio de cortes de selección)", loc="left", pad=30)
ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.06))
guardar_fig(fig, "E4_sensibilidad_hiperparametros")

# %% [markdown]
# ---
# ## 8. Prueba temporal final — **episodio sumativo E5** (se ejecuta una sola vez)
# Se aplican las 12 configuraciones finalistas **congeladas** al corte 2023 (atributos con información hasta 2023) y se contrastan con la incidencia notificada de 2024. Si ya existe el resultado, se carga en lugar de recalcular, para garantizar que el periodo reservado se consulte una sola vez.

# %%
ARCHIVO_TEST = DIRS["tab"] / "E5_prueba_final.csv"
ARCHIVO_TEST_EXTRA = DIRS["prot"] / "E5_prueba_final_replicas.npz"
prot_actual = json.loads((DIRS["prot"] / "protocolo_congelado.json").read_text(encoding="utf-8"))
assert prot_actual["elegida"]["rep"] == CFG_ELEGIDA[0] and prot_actual["elegida"]["alg"] == CFG_ELEGIDA[1]
FORZAR_PRUEBA = os.environ.get("FORZAR_PRUEBA", "0") == "1"

if ARCHIVO_TEST.exists() and ARCHIVO_TEST_EXTRA.exists() and not FORZAR_PRUEBA:
    fin_test = pd.read_csv(ARCHIVO_TEST)
    z = np.load(ARCHIVO_TEST_EXTRA, allow_pickle=True)
    EXTRA_TEST = z["extra"].item()
    print("Resultado de prueba existente cargado (no se vuelve a consultar el periodo reservado).")
else:
    out = Parallel(n_jobs=-1)(delayed(evaluar)(r, a, hp, t, N_BOOT) for (r, a, i, hp) in FINALISTAS for t in TEST_CUTS)
    rows, EXTRA_TEST = [], {}
    for ((r, a, i, hp), t), (m, ex) in zip([(f, t) for f in FINALISTAS for t in TEST_CUTS], out):
        m["hp_id"] = i; rows.append(m); EXTRA_TEST[(r, a, t)] = {k: v for k, v in ex.items() if k != "labels"}
    fin_test = pd.DataFrame(rows)
    fin_test["hash_protocolo"] = HASH_PROTOCOLO
    fin_test.to_csv(ARCHIVO_TEST, index=False)
    np.savez(ARCHIVO_TEST_EXTRA, extra=np.array(EXTRA_TEST, dtype=object))
    print("Prueba final ejecutada con el protocolo", HASH_PROTOCOLO[:12])
fin_test[cols_ver].round(3)

# %%
abl_test = ablacion(EXTRA_TEST, TEST_CUTS)
abl_test.to_csv(DIRS["tab"] / "E5_ablacion_prueba.csv", index=False)
abl_test.round(4)

# %%
def he4_eval(abl, cortes, alg):
    d = abl[(abl.alg == alg) & (abl.contraste == "R4 − R1")]
    ok = {}
    for met in ["ARI", "ε² t+1"]:
        dd = d[d.metrica == met]
        ok[met] = bool(len(dd) == len(cortes) and dd.IC_excluye_0_positivo.all())
    return ok

he4_sel = he4_eval(abl_sel, SEL_CUTS, aE)
he4_test = he4_eval(abl_test, TEST_CUTS, aE)
HE4_TODOS = {a: dict(seleccion=he4_eval(abl_sel, SEL_CUTS, a), prueba=he4_eval(abl_test, TEST_CUTS, a)) for a in ALGS}
HE4 = dict(algoritmo=aE, seleccion=he4_sel, prueba=he4_test,
           cumple_seleccion=all(he4_sel.values()), cumple_prueba=all(he4_test.values()))
ft = fin_test[(fin_test.rep == rE) & (fin_test.alg == aE)].iloc[0]
HE5 = dict(eps2_perfil=ft.eps2_perfil, eps2_base=ft.eps2_base, ganancia=ft.ganancia_eps2,
           ganancia_ic=(ft.ganancia_lo, ft.ganancia_hi), jaccard_medio=ft.jaccard_medio,
           supera_referencia=bool(ft.ganancia_eps2 > 0), supera_referencia_ic=bool(ft.ganancia_lo > 0),
           jaccard_ok=bool(ft.jaccard_medio >= UMBRAL_JACCARD))
HE5["cumple"] = HE5["supera_referencia"] and HE5["jaccard_ok"]
fs = fin_sel[(fin_sel.rep == rE) & (fin_sel.alg == aE)]
HE5["cumple_seleccion"] = bool((fs.ganancia_eps2 > 0).all() and (fs.jaccard_medio >= UMBRAL_JACCARD).all())
print("HE4:", HE4); print("HE5:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in HE5.items()})

# %% [markdown]
# ---
# ## 9. Perfiles distritales: contraste espacial, fichas y mapas (OE5 · E5 · E6)
# ### 9.1 Perfiles de la configuración elegida en el corte de prueba

# %%
t_fin = TEST_CUTS[-1]
F_fin = FEAT[t_fin]
lab_fin = etiquetas(CFG_ELEGIDA, t_fin)
perf = F_fin.set_index("ubigeo_h").join(lab_fin.rename("perfil")).join(RES[t_fin].set_index("ubigeo_h")[["inc_t1", "casos_t1"]])
perf["inc_t"] = np.expm1(perf["log_inc"])
perf = perf.join(silver_geo.set_index("ubigeo_h")[["dep", "prov", "dist"]])
# reetiquetar perfiles por incidencia mediana (solo para presentación; el número sigue siendo nominal)
orden_p = perf[perf.perfil >= 0].groupby("perfil").inc_t.median().sort_values(ascending=False).index
ren = {old: f"P{j + 1}" for j, old in enumerate(orden_p)}
perf["perfil_lbl"] = perf.perfil.map(ren)
perf.loc[perf.perfil == -1, "perfil_lbl"] = "Ruido"
perf.loc[~perf.elegible, "perfil_lbl"] = "Sin información suficiente"
perf.reset_index().drop(columns=["geometry"], errors="ignore").to_csv(DIRS["tab"] / "perfiles_distritales_prueba.csv", index=False)
perf.perfil_lbl.value_counts()

# %% [markdown]
# ### 9.2 Contraste espacial: Moran local (LISA) y Gi* sobre indicadores binarios de pertenencia
# Se calculan sobre los distritos elegibles con contigüidad Queen (islas con kNN) y 999 permutaciones; *p* ajustados por FDR. Recordatorio (sección 2.2.12): si la representación incluye contexto espacial, la concentración observada es en parte inducida y aporta **coherencia descriptiva, no independencia estadística**.

# %%
eleg = perf[perf.elegible].index.tolist()
sub_neigh = {u: [v for v in neigh_q[u] if v in set(eleg)] for u in eleg}
coords_e = np.radians(silver_geo.set_index("ubigeo_h").loc[eleg, ["lat", "lon"]].values)
_, kn = BallTree(coords_e, metric="haversine").query(coords_e, k=KNN_K + 1)
for j, u in enumerate(eleg):
    if not sub_neigh[u]:
        sub_neigh[u] = [eleg[x] for x in kn[j][1:]]
W_e = libpysal.weights.W(sub_neigh, id_order=eleg, silence_warnings=True); W_e.transform = "r"
espacial = []
LISA_HH = pd.Series(False, index=eleg); GI_HOT = pd.Series("", index=eleg)
for p in sorted([x for x in perf.perfil_lbl.unique() if x.startswith("P")]):
    yb = (perf.loc[eleg, "perfil_lbl"] == p).astype(float).values
    mg = Moran(yb, W_e, permutations=N_PERM)
    ml = Moran_Local(yb, W_e, permutations=N_PERM, seed=SEED)
    gl = G_Local(yb, W_e, star=True, permutations=N_PERM, seed=SEED, transform="R")
    q_l, q_g = bh(ml.p_sim), bh(gl.p_sim)
    hh = (ml.q == 1) & (q_l < 0.05) & (yb == 1)
    hot = (gl.Zs > 0) & (q_g < 0.05)
    LISA_HH[hh] = True; GI_HOT[hot & (GI_HOT == "")] = p
    espacial.append(dict(perfil=p, distritos=int(yb.sum()), moran_global=mg.I, p_global=mg.p_sim,
                         lisa_HH_fdr=int(hh.sum()), gi_hotspots_fdr=int(hot.sum())))
espacial = pd.DataFrame(espacial)
espacial.to_csv(DIRS["tab"] / "E5_contraste_espacial.csv", index=False)
espacial.round(3)

# %% [markdown]
# ### 9.3 Fichas de perfil
# Cada ficha indica periodo, número de distritos, cobertura, características distintivas (medianas e IQR de las variables originales), estabilidad del grupo, validación con t + 1 y limitaciones. La **etiqueta narrativa es sugerida** a partir de los indicadores y debe revisarse (sección 2.2.15).

# %%
VARS_FICHA = {"inc_t": "Incidencia t (×100 mil)", "persist_t": "Persistencia t", "persist_win": "Persistencia ventana",
              "conc_win": "Concentración estacional", "var_interanual": "Variación interanual",
              "wlag_log_inc": "Incidencia del entorno (log)", "inc_t1": "Incidencia t+1 (validación)"}
ref_med = perf[perf.elegible][list(VARS_FICHA)].median()
ref_iqr = perf[perf.elegible][list(VARS_FICHA)].quantile(.75) - perf[perf.elegible][list(VARS_FICHA)].quantile(.25)
jac_fin = {}
X_fin = matriz(F_fin[F_fin.elegible].reset_index(drop=True), rE)
lab_arr = lab_fin.values
for b, idx in enumerate(BOOT[t_fin][:N_BOOT]):
    u = np.unique(idx)
    for c, v in jaccard_por_grupo(lab_arr[u], ajustar(aE, hpE, X_fin[u], SEED + b + 1)).items():
        jac_fin.setdefault(c, []).append(v)

def etiqueta_narrativa(z):
    partes = []
    partes.append("incidencia alta" if z["inc_t"] > 0.5 else "incidencia baja" if z["inc_t"] < -0.5 else "incidencia intermedia")
    if z["persist_win"] > 0.5: partes.append("transmisión persistente")
    elif z["persist_win"] < -0.3: partes.append("notificación esporádica")
    if z["conc_win"] > 0.5: partes.append("muy estacional")
    if z["var_interanual"] > 0.5: partes.append("alta variación interanual")
    if z["wlag_log_inc"] > 0.5: partes.append("entorno con alta incidencia")
    return ", ".join(partes)

fichas = []
for p in sorted(perf.perfil_lbl.unique(), key=lambda s: (not s.startswith("P"), s)):
    d = perf[perf.perfil_lbl == p]
    if p == "Sin información suficiente":
        continue
    med = d[list(VARS_FICHA)].median(); q1 = d[list(VARS_FICHA)].quantile(.25); q3 = d[list(VARS_FICHA)].quantile(.75)
    z = (med - ref_med) / ref_iqr.replace(0, np.nan)
    num = {v: k for k, v in ren.items()}.get(p)
    fichas.append(dict(
        perfil=p, periodo=f"atributos {t_fin - W_YEARS + 1}–{t_fin}; validación {t_fin + 1}",
        distritos=len(d), pct_elegibles=f"{100 * len(d) / perf.elegible.sum():.1f} %",
        casos_t=int(d.casos_t.sum()), casos_t1=int(d.casos_t1.fillna(0).sum()),
        jaccard_grupo=np.mean(jac_fin[num]) if num in jac_fin else np.nan,
        etiqueta_sugerida=etiqueta_narrativa(z.fillna(0)) if p.startswith("P") else "observaciones atípicas (no forman grupo denso)",
        departamentos=", ".join(d.dep.value_counts().head(3).index),
        distritos_ejemplo=", ".join((d.sort_values("casos_t", ascending=False).dist.head(5)).str.title()),
        **{f"{lbl} med [IQR]": f"{med[k]:.2f} [{q1[k]:.2f}–{q3[k]:.2f}]" for k, lbl in VARS_FICHA.items()}))
fichas = pd.DataFrame(fichas)
fichas.to_csv(DIRS["fichas"] / "fichas_perfiles_prueba.csv", index=False)
for _, f in fichas.iterrows():
    txt = f"# Ficha de perfil {f.perfil}\n\n" + "\n".join(f"- **{k}**: {v}" for k, v in f.items() if k != "perfil") + \
          f"\n\n**Configuración:** {rE} · {aE} · {hpE}\n\n**Limitaciones:** dengue notificado (no transmisión total); " \
          f"denominador {FUENTE_POB}; fuente sin tipo de diagnóstico; etiqueta narrativa sugerida, pendiente de revisión experta.\n"
    (DIRS["fichas"] / f"ficha_{f.perfil.replace(' ', '_')}.md").write_text(txt, encoding="utf-8")
fichas.T

# %% [markdown]
# ### 9.4 Mapas distritales: perfiles, ruido y falta de información; puntos calientes Gi*

# %%
mapa = silver_geo.merge(perf[["perfil_lbl"]].reset_index(), on="ubigeo_h", how="left")
mapa["perfil_lbl"] = mapa.perfil_lbl.fillna("Sin información suficiente")
perf_lbls = sorted([p for p in mapa.perfil_lbl.unique() if p.startswith("P")], key=lambda s: int(s[1:]))
col_p = {p: PALETA[i % len(PALETA)] for i, p in enumerate(perf_lbls)}
fig, axes = plt.subplots(1, 2, figsize=(13, 8.2))
ax = axes[0]
mapa[mapa.perfil_lbl == "Sin información suficiente"].plot(ax=ax, color=GRIS_SININFO, edgecolor="white", linewidth=0.15)
mapa[mapa.perfil_lbl == "Ruido"].plot(ax=ax, color="white", edgecolor=GRIS_RUIDO, hatch="////", linewidth=0.3)
for p in perf_lbls:
    mapa[mapa.perfil_lbl == p].plot(ax=ax, color=col_p[p], edgecolor="white", linewidth=0.2)
hand = [mpatches.Patch(color=col_p[p], label=f"{p}: {fichas.set_index('perfil').loc[p, 'etiqueta_sugerida']}" if p in fichas.perfil.values else p) for p in perf_lbls]
hand += [mpatches.Patch(facecolor="white", edgecolor=GRIS_RUIDO, hatch="////", label="Ruido (atípico)"),
         mpatches.Patch(color=GRIS_SININFO, label="Sin información suficiente")]
ax.legend(handles=hand, loc="lower left", fontsize=7.5, frameon=False)
ax.set_title(f"Perfiles distritales {rE}·{aE} — atributos hasta {t_fin}", loc="left"); ax.axis("off")
ax = axes[1]
mapa.plot(ax=ax, color=GRIS_SININFO, edgecolor="white", linewidth=0.15)
hot = mapa.merge(GI_HOT.rename("hot").reset_index().rename(columns={"index": "ubigeo_h"}), on="ubigeo_h")
for p in perf_lbls:
    hot[hot.hot == p].plot(ax=ax, color=col_p[p], edgecolor="white", linewidth=0.2)
ax.legend(handles=[mpatches.Patch(color=col_p[p], label=f"Punto caliente Gi* de {p}") for p in perf_lbls if (hot.hot == p).any()],
          loc="lower left", fontsize=7.5, frameon=False)
ax.set_title("Concentración espacial de la pertenencia (Gi*, FDR < 0.05)", loc="left"); ax.axis("off")
guardar_fig(fig, "E5_mapa_perfiles_y_gi")

# %% [markdown]
# ### 9.5 Series temporales representativas por perfil (incidencia semanal agregada: casos del perfil / población del perfil)

# %%
años_v = list(range(t_fin - W_YEARS + 1, t_fin + 1))
fig, ax = plt.subplots(figsize=(12, 3.6))
for p in perf_lbls:
    us = [u for u in perf.index[perf.perfil_lbl == p] if u in DI]
    serie = []
    for a in años_v:
        n = N_SEMANAS[a]
        c = CUBO[[DI[u] for u in us], a - PRIMER_ANIO, :n].sum(0)
        serie.extend(1e5 * c / POB.loc[us, a].sum())
    ax.plot(serie, color=col_p[p], lw=1.6, label=p)
pos = np.cumsum([0] + [N_SEMANAS[a] for a in años_v])
ax.set_xticks(pos[:-1] + 26, años_v)
for x in pos[1:-1]:
    ax.axvline(x, color="#dddddd", lw=0.8)
ax.set_ylabel("incidencia semanal agregada\ndel perfil (por 100 mil)"); ax.set_yscale("symlog", linthresh=0.1)
ax.set_ylim(bottom=0)
ax.legend(frameon=False, ncol=len(perf_lbls), loc="upper left"); ax.set_title("Series representativas por perfil")
guardar_fig(fig, "E5_series_por_perfil")

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
datos = [np.log1p(perf.loc[perf.perfil_lbl == p, "inc_t1"].dropna()) for p in perf_lbls]
bp = ax.boxplot(datos, tick_labels=perf_lbls, patch_artist=True, widths=0.55, medianprops=dict(color="#191919"))
for patch, p in zip(bp["boxes"], perf_lbls):
    patch.set_facecolor(col_p[p]); patch.set_alpha(0.75)
ax.set_ylabel(f"log(1 + incidencia {t_fin + 1})")
ax.set_title(f"Validación con el periodo reservado: ε² = {HE5['eps2_perfil']:.3f} (referencia por cuantiles: {HE5['eps2_base']:.3f})")
guardar_fig(fig, "E5_validacion_t1")

# %% [markdown]
# ### 9.6 Episodio opcional E6 — instrumento de revisión de interpretabilidad
# Se deja definido **antes** de cualquier aplicación (no se afirma que haya ocurrido).
#
# | Ítem | Pregunta (escala 1–5 o abierta) |
# |---|---|
# | C1 | ¿La ficha permite identificar qué distingue al perfil de los demás? |
# | C2 | ¿La etiqueta sugerida es coherente con los indicadores mostrados? |
# | C3 | ¿El mapa diferencia claramente ruido y falta de información de baja incidencia? |
# | C4 | ¿Las limitaciones declaradas son suficientes para un uso exploratorio? |
# | C5 | Indique un distrito cuyo perfil le parezca inesperado y por qué (abierta). |

# %% [markdown]
# ---
# ## 10. Veredicto de hipótesis y reproducibilidad
# Regla (sección 3.10): **respaldada** si el criterio se cumple en el periodo de prueba; **parcialmente respaldada** si solo se cumple en selección; **no respaldada** en los demás casos.

# %%
def estado(test, sel=None):
    if test:
        return "Respaldada"
    return "Parcialmente respaldada" if sel else "No respaldada"

veredicto = pd.DataFrame([
    dict(hipotesis="HE1", criterio="≥ 95 % de casos conciliados; exclusiones documentadas; reproducción exacta",
         evidencia=f"conciliación {HE1['conciliacion_casos']:.2%} (directa {HE1['conciliacion_directa']:.2%}); reproducción = {HE1['reproduccion_exacta']}",
         estado=estado(HE1["cumple"])),
    dict(hipotesis="HE2", criterio="Sin fuga (pruebas automáticas) y |r| < 0.90 entre retenidos",
         evidencia=f"pruebas de fuga = {HE2['sin_fuga']}; |r| máx = {HE2['max_abs_r']:.3f}; descartados: {descartados or 'ninguno'}",
         estado=estado(HE2["cumple"])),
    dict(hipotesis="HE3", criterio="≥ 2 configuraciones no dominadas en selección",
         evidencia=f"{HE3['no_dominadas_finalistas']} de {len(fin)} finalistas no dominados ({HE3['no_dominadas_todas']} entre todas las válidas)",
         estado="Respaldada" if HE3["cumple"] else "No respaldada"),
    dict(hipotesis="HE4", criterio=f"R4 − R1 ({aE}) > 0 en ARI y ε² t+1, IC 95 % excluye 0, en ambas ventanas de selección y en prueba",
         evidencia=f"{aE}: selección {HE4['seleccion']}; prueba {HE4['prueba']} | complementario: " +
                   "; ".join(f"{a}: sel {v['seleccion']}, prueba {v['prueba']}" for a, v in HE4_TODOS.items() if a != aE),
         estado=estado(HE4["cumple_prueba"] and HE4["cumple_seleccion"], HE4["cumple_seleccion"])),
    dict(hipotesis="HE5", criterio="ε² perfil > ε² referencia por cuantiles en t+1 reservado y Jaccard medio ≥ 0.75",
         evidencia=f"ε² {HE5['eps2_perfil']:.3f} vs {HE5['eps2_base']:.3f} (ganancia IC95 [{HE5['ganancia_ic'][0]:.3f}, {HE5['ganancia_ic'][1]:.3f}]); Jaccard {HE5['jaccard_medio']:.3f}",
         estado=estado(HE5["cumple"], HE5["cumple_seleccion"])),
])
veredicto.to_csv(DIRS["tab"] / "veredicto_hipotesis.csv", index=False)
veredicto.style.set_properties(**{"text-align": "left", "white-space": "pre-wrap"})

# %%
import sklearn, scipy, matplotlib as mpl
entorno = dict(python=sys.version.split()[0], plataforma=platform.platform(), numpy=np.__version__, pandas=pd.__version__,
               scikit_learn=sklearn.__version__, scipy=scipy.__version__, geopandas=gpd.__version__, libpysal=libpysal.__version__,
               matplotlib=mpl.__version__, hdbscan=HDBSCAN_IMPL, semilla=SEED, sha256_fuente=SHA_RAW,
               huella_silver=HUELLA_SILVER, hash_protocolo=HASH_PROTOCOLO, fuente_poblacion=FUENTE_POB,
               ejecutado=dt.datetime.now().isoformat(timespec="seconds"))
(DIRS["prot"] / "entorno_ejecucion.json").write_text(json.dumps(entorno, indent=1, ensure_ascii=False), encoding="utf-8")
pd.Series(entorno).to_frame("valor")

# %% [markdown]
# ### Limitaciones a reportar en la tesis
# 1. **Denominador aproximado** si no se aporta el archivo oficial distrito-año (INEI/MINSA): densidad 2020 × trayectoria departamental. Colocar `data/external/poblacion_distrital_oficial.csv` (columnas `ubigeo, ano, poblacion`) y re-ejecutar.
# 2. **Sin tipo de diagnóstico** en la fuente abierta: no se puede excluir sospechosos ni hacer la sensibilidad "solo confirmados".
# 3. **Cartografía base anterior a 2015**: 59 distritos nuevos integrados a su distrito de origen (11 asignados manualmente por ley de creación; los marcados "verificar" deben confirmarse) y 8 geometrías vacías aproximadas por círculos de área oficial.
# 4. **Filas repetidas** (≈ 15 %) conservadas por falta de identificador personal; su efecto puede evaluarse como sensibilidad adicional.
# 5. **Año 2025 no disponible**: la prueba final usa un solo año reservado (2024); la nota de la Tabla 2 prevé esta redefinición.
# 6. 2018 presenta muy pocas notificaciones; afecta la ventana de los cortes 2018–2022 (posible subregistro, no ausencia de transmisión).
