# Caso 8: Categorización y Enrutamiento Automático de Reclamos en Servicios de Saneamiento (SUNASS)

Repositorio del trabajo académico **Desarrollo de Aplicación ML** — Universidad Peruana Los Andes (UPLA).

## Estructura del Proyecto
```
repo_caso8_sunass_ml/
├── data/
│   └── sunass_resoluciones_ejemplo.csv   # Dataset de ejemplo con esquema SUNASS
├── src/
│   └── main_caso8_sunass.py              # Pipeline completo (Fases 1 a 4)
├── results/                              # Gráficos y tablas CSV generadas
├── requirements.txt
└── README.md
```

## Cómo ejecutar
```bash
pip install -r requirements.txt
python src/main_caso8_sunass.py --data data/sunass_resoluciones_ejemplo.csv
```

Para usar el dataset oficial completo descargado desde la Plataforma Nacional de Datos Abiertos del Perú:
https://www.datosabiertos.gob.pe/dataset/resoluciones-emitidas-en-segunda-instancia-administrativa-nivel-nacional-sunass

## Algoritmos Evaluados
- **SVM Lineal (`LinearSVC`)** con matrices dispersas CSR y escalado estándar.
- **K-Vecinos Cercanos (`KNN`, `k=11`, métrica `cosine`)** sobre espacio disperso.
- **Árbol de Decisión (`DecisionTreeClassifier`, `max_depth=8`)** sin escalado numérico.
