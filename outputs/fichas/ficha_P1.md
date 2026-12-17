# Ficha de perfil P1

- **periodo**: atributos 2019–2023; validación 2024
- **distritos**: 445
- **pct_elegibles**: 78.1 %
- **casos_t**: 229123
- **casos_t1**: 255405
- **jaccard_grupo**: 0.06993820630553746
- **etiqueta_sugerida**: incidencia intermedia
- **departamentos**: SAN MARTIN, LIMA, PIURA
- **distritos_ejemplo**: Piura, Chiclayo, Sullana, Tumbes, La Esperanza
- **Incidencia t (×100 mil) med [IQR]**: 709.80 [181.09–1873.94]
- **Persistencia t med [IQR]**: 0.52 [0.23–0.75]
- **Persistencia ventana med [IQR]**: 0.18 [0.08–0.34]
- **Concentración estacional med [IQR]**: 0.75 [0.62–0.85]
- **Variación interanual med [IQR]**: 0.66 [0.08–1.48]
- **Incidencia del entorno (log) med [IQR]**: 5.52 [4.31–6.63]
- **Incidencia t+1 (validación) med [IQR]**: 531.38 [204.41–1661.16]

**Configuración:** R3 · HDBSCAN · {'min_cluster_size': 40, 'min_samples': 5}

**Limitaciones:** dengue notificado (no transmisión total); denominador aproximación (densidad INEI 2020 × trayectoria departamental); fuente sin tipo de diagnóstico; etiqueta narrativa sugerida, pendiente de revisión experta.
