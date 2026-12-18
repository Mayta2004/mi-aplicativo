"""
Proyecto: Desarrollo de Aplicación ML - Caso 8 (SUNASS)
Categorización y Enrutamiento Automático de Reclamos en Servicios de Saneamiento
Autor: Antony Mayta Poma (Universidad Peruana Los Andes - UPLA)
"""

import os
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


def cargar_datos(ruta_csv: str) -> pd.DataFrame:
    if not os.path.exists(ruta_csv):
        raise FileNotFoundError(
            f"No se encontró el archivo {ruta_csv}. "
            "Descargue el dataset oficial de SUNASS desde https://www.datosabiertos.gob.pe/ "
            "o use data/sunass_resoluciones_ejemplo.csv."
        )
    df = pd.read_csv(ruta_csv)
    print(f"[INFO] Dataset cargado: {df.shape[0]} filas x {df.shape[1]} columnas")
    return df


def limpiar_datos(df: pd.DataFrame, num_cols: list, cat_cols: list) -> pd.DataFrame:
    df_clean = df.copy()
    for c in num_cols:
        if df_clean[c].isna().sum() > 0:
            df_clean[c] = df_clean[c].fillna(df_clean[c].median())
    for c in cat_cols:
        if df_clean[c].isna().sum() > 0:
            df_clean[c] = df_clean[c].fillna(df_clean[c].mode()[0])
    return df_clean


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Caso 8 SUNASS")
    parser.add_argument("--data", type=str, default="data/sunass_resoluciones_ejemplo.csv", help="Ruta al CSV")
    parser.add_argument("--outdir", type=str, default="results", help="Carpeta de salida")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = cargar_datos(args.data)

    num_cols = ['ANIO_EMISION', 'MES_EMISION', 'PLAZO_DIAS_HABILES', 'MONTO_RECLAMADO_SOLES', 'TIENE_MEDIDOR', 'REINCIDENCIA_USUARIO']
    cat_cols = ['EMPRESA_PRESTADORA', 'LOCALIDAD', 'MATERIA_RECLAMO', 'TIPO_USUARIO', 'CANAL_INGRESO']
    target_col = 'RESULTADO_RESOLUCION'

    df_clean = limpiar_datos(df, num_cols, cat_cols)

    # 1. Matriz de correlación
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(df_clean[num_cols].corr(), annot=True, fmt='.2f', cmap='Blues', square=True, linewidths=0.5)
    plt.title('Matriz de Correlación - Variables Numéricas (SUNASS)', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, 'fig1_correlacion.png'), dpi=150)
    plt.close()

    X = df_clean[num_cols + cat_cols]
    y = df_clean[target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    # 2. Preprocesamiento diferencial (One-Hot sparse + escalado selectivo)
    preproc_sparse = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True), cat_cols)
    ])
    preproc_tree = ColumnTransformer([
        ('num', 'passthrough', num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True), cat_cols)
    ])

    X_train_sp = preproc_sparse.fit_transform(X_train)
    X_test_sp = preproc_sparse.transform(X_test)
    X_train_tr = preproc_tree.fit_transform(X_train)
    X_test_tr = preproc_tree.transform(X_test)

    n_total = X_train_sp.shape[0] * X_train_sp.shape[1]
    nnz = X_train_sp.nnz
    sparsity = (1 - nnz / n_total) * 100
    print(f"[INFO] Dimensión tras One-Hot: {X_train_sp.shape} | Dispersión (Sparsity): {sparsity:.2f}%")

    # 3. Entrenamiento y comparación sistémica
    models = {
        'SVM Lineal (LinearSVC)': (LinearSVC(C=0.5, dual='auto', max_iter=5000, random_state=42), X_train_sp, X_test_sp, 'Alto (coeficientes)'),
        'KNN (k=11, cosine)': (KNeighborsClassifier(n_neighbors=11, metric='cosine'), X_train_sp, X_test_sp, 'Bajo'),
        'Árbol de Decisión (max_depth=8)': (DecisionTreeClassifier(max_depth=8, random_state=42), X_train_tr, X_test_tr, 'Alto (reglas)')
    }

    rows = []
    trained = {}
    for name, (clf, Xtr, Xte, expl) in models.items():
        t0 = time.perf_counter()
        clf.fit(Xtr, y_train)
        t_train = time.perf_counter() - t0

        t0 = time.perf_counter()
        y_pred = clf.predict(Xte)
        t_inf = time.perf_counter() - t0

        rows.append({
            'Algoritmo': name,
            'Accuracy': round(accuracy_score(y_test, y_pred), 4),
            'Precision': round(precision_score(y_test, y_pred, average='weighted', zero_division=0), 4),
            'Recall': round(recall_score(y_test, y_pred, average='weighted', zero_division=0), 4),
            'F1-Score': round(f1_score(y_test, y_pred, average='weighted', zero_division=0), 4),
            'T. Entrenamiento (s)': round(t_train, 4),
            'T. Inferencia (s)': round(t_inf, 4),
            'Explicabilidad': expl
        })
        trained[name] = clf

    res_df = pd.DataFrame(rows)
    res_df.to_csv(os.path.join(args.outdir, 'comparativa_modelos.csv'), index=False)
    print("
=== CUADRO COMPARATIVO ===")
    print(res_df.to_string(index=False))

    # 4. Perturbación y robustez (30% degradación en MATERIA_RECLAMO)
    X_test_deg = X_test.copy()
    np.random.seed(42)
    deg_idx = np.random.choice(X_test_deg.index, size=int(0.30 * len(X_test_deg)), replace=False)
    X_test_deg.loc[deg_idx, 'MATERIA_RECLAMO'] = 'NO_ESPECIFICADO_O_CORRUPTO'
    X_test_deg_sp = preproc_sparse.transform(X_test_deg)
    X_test_deg_tr = preproc_tree.transform(X_test_deg)

    pert_rows = []
    for name, clf in trained.items():
        X_base = X_test_tr if 'Árbol' in name else X_test_sp
        X_deg = X_test_deg_tr if 'Árbol' in name else X_test_deg_sp
        f1_base = f1_score(y_test, clf.predict(X_base), average='weighted', zero_division=0)
        f1_deg = f1_score(y_test, clf.predict(X_deg), average='weighted', zero_division=0)
        pert_rows.append({
            'Algoritmo': name,
            'F1 Base': round(f1_base, 4),
            'F1 con 30% Degradación': round(f1_deg, 4),
            'Caída Relativa (%)': round(((f1_base - f1_deg) / f1_base) * 100, 2)
        })

    pert_df = pd.DataFrame(pert_rows)
    pert_df.to_csv(os.path.join(args.outdir, 'analisis_perturbacion.csv'), index=False)
    print("
=== ANÁLISIS DE PERTURBACIÓN (30% DEGRADACIÓN) ===")
    print(pert_df.to_string(index=False))


if __name__ == "__main__":
    main()
