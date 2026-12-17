# Ficha de perfil Ruido

- **periodo**: atributos 2019–2023; validación 2024
- **distritos**: 83
- **pct_elegibles**: 14.6 %
- **casos_t**: 27517
- **casos_t1**: 15510
- **jaccard_grupo**: nan
- **etiqueta_sugerida**: observaciones atípicas (no forman grupo denso)
- **departamentos**: CAJAMARCA, AMAZONAS, LORETO
- **distritos_ejemplo**: Castilla, Jaen, Yarinacocha, Nepeña, Bagua
- **Incidencia t (×100 mil) med [IQR]**: 179.57 [8.16–947.46]
- **Persistencia t med [IQR]**: 0.17 [0.02–0.63]
- **Persistencia ventana med [IQR]**: 0.10 [0.02–0.32]
- **Concentración estacional med [IQR]**: 0.74 [0.61–0.94]
- **Variación interanual med [IQR]**: 0.41 [0.00–0.94]
- **Incidencia del entorno (log) med [IQR]**: 5.11 [2.85–6.40]
- **Incidencia t+1 (validación) med [IQR]**: 223.11 [30.09–532.87]

**Configuración:** R3 · HDBSCAN · {'min_cluster_size': 40, 'min_samples': 5}

**Limitaciones:** dengue notificado (no transmisión total); denominador aproximación (densidad INEI 2020 × trayectoria departamental); fuente sin tipo de diagnóstico; etiqueta narrativa sugerida, pendiente de revisión experta.
