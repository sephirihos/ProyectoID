# Ficha de perfil P2

- **periodo**: atributos 2019–2023; validación 2024
- **distritos**: 42
- **pct_elegibles**: 7.4 %
- **casos_t**: 1
- **casos_t1**: 21
- **jaccard_grupo**: 0.0
- **etiqueta_sugerida**: incidencia intermedia, notificación esporádica, muy estacional
- **departamentos**: AYACUCHO, CAJAMARCA, CUSCO
- **distritos_ejemplo**: Cajamarca, Churuja, Huancayo, Santa Teresa, Kosñipata
- **Incidencia t (×100 mil) med [IQR]**: 0.00 [0.00–0.00]
- **Persistencia t med [IQR]**: 0.00 [0.00–0.00]
- **Persistencia ventana med [IQR]**: 0.00 [0.00–0.01]
- **Concentración estacional med [IQR]**: 1.00 [1.00–1.00]
- **Variación interanual med [IQR]**: 0.00 [0.00–0.00]
- **Incidencia del entorno (log) med [IQR]**: 0.50 [0.00–1.78]
- **Incidencia t+1 (validación) med [IQR]**: 0.00 [0.00–0.00]

**Configuración:** R3 · HDBSCAN · {'min_cluster_size': 40, 'min_samples': 5}

**Limitaciones:** dengue notificado (no transmisión total); denominador aproximación (densidad INEI 2020 × trayectoria departamental); fuente sin tipo de diagnóstico; etiqueta narrativa sugerida, pendiente de revisión experta.
