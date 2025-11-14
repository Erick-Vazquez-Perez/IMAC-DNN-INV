"""
Módulo para carga y validación de datos.
"""
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime
import config

def load_data(file):
    """
    Carga datos desde archivo subido.
    
    Args:
        file: Archivo subido por Streamlit
    
    Returns:
        DataFrame con los datos cargados
    """
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.name.endswith('.xlsx') or file.name.endswith('.xls'):
            df = pd.read_excel(file)
        else:
            raise ValueError("Formato de archivo no soportado. Use CSV o Excel.")
        
        return df
    
    except Exception as e:
        st.error(f"Error al cargar el archivo: {str(e)}")
        return None

def validate_dataset_structure(df):
    """
    Valida que el dataset tenga la estructura esperada.
    
    Args:
        df: DataFrame a validar
    
    Returns:
        Tupla (es_valido, lista_de_errores, lista_de_advertencias)
    """
    errors = []
    warnings = []
    
    # Verificar variables demográficas
    for var in config.DEMOGRAPHIC_VARS:
        if var not in df.columns:
            errors.append(f"Falta variable demográfica: {var}")
    
    # Verificar biomarcadores (advertencia si faltan algunos)
    missing_biomarkers = [b for b in config.BIOMARKERS if b not in df.columns]
    if missing_biomarkers:
        if len(missing_biomarkers) > len(config.BIOMARKERS) * 0.5:
            errors.append(f"Faltan muchos biomarcadores ({len(missing_biomarkers)}/{len(config.BIOMARKERS)})")
        else:
            warnings.append(f"Faltan algunos biomarcadores: {', '.join(missing_biomarkers[:5])}...")
    
    # Verificar variables técnicas (advertencia)
    missing_technical = [v for v in config.TECHNICAL_VARS if v not in df.columns]
    if missing_technical:
        warnings.append(f"Faltan algunas variables técnicas: {', '.join(missing_technical[:3])}...")
    
    # Verificar variables diagnósticas (crítico)
    for var in config.DIAGNOSTIC_VARS:
        if var not in df.columns:
            if var == config.TARGET_VAR:
                errors.append(f"CRÍTICO: Falta variable objetivo '{config.TARGET_VAR}'")
            elif var == config.COMPARISON_VAR:
                errors.append(f"CRÍTICO: Falta variable de comparación '{config.COMPARISON_VAR}'")
            else:
                warnings.append(f"Falta variable diagnóstica: {var}")
    
    # Verificar que target tenga las clases esperadas
    if config.TARGET_VAR in df.columns:
        unique_classes = df[config.TARGET_VAR].dropna().unique()
        expected_classes = set(config.TARGET_CLASSES)
        actual_classes = set(unique_classes)
        
        if not expected_classes.issubset(actual_classes):
            missing_classes = expected_classes - actual_classes
            warnings.append(f"Faltan algunas clases en {config.TARGET_VAR}: {missing_classes}")
        
        unexpected_classes = actual_classes - expected_classes
        if unexpected_classes:
            warnings.append(f"Clases inesperadas en {config.TARGET_VAR}: {unexpected_classes}")
    
    # Verificar tipos de datos
    if 'age' in df.columns:
        if not pd.api.types.is_numeric_dtype(df['age']):
            errors.append("La variable 'age' debe ser numérica")
    
    # Verificar valores razonables en edad
    if 'age' in df.columns and pd.api.types.is_numeric_dtype(df['age']):
        age_min = df['age'].min()
        age_max = df['age'].max()
        if age_min < 0 or age_max > 120:
            warnings.append(f"Valores de edad fuera de rango razonable: {age_min} - {age_max}")
    
    is_valid = len(errors) == 0
    
    return is_valid, errors, warnings

def get_dataset_info(df):
    """
    Obtiene información general del dataset.
    
    Args:
        df: DataFrame
    
    Returns:
        Diccionario con información del dataset
    """
    info = {
        'n_rows': len(df),
        'n_columns': len(df.columns),
        'n_numeric': len(df.select_dtypes(include=[np.number]).columns),
        'n_categorical': len(df.select_dtypes(include=['object', 'category']).columns),
        'n_datetime': len(df.select_dtypes(include=['datetime64']).columns),
        'memory_usage': df.memory_usage(deep=True).sum(),
        'duplicated_rows': df.duplicated().sum(),
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.to_dict()
    }
    
    return info

def get_missing_values_summary(df):
    """
    Obtiene resumen de valores faltantes.
    
    Args:
        df: DataFrame
    
    Returns:
        DataFrame con información de valores faltantes
    """
    missing = pd.DataFrame({
        'Column': df.columns,
        'Missing_Count': df.isnull().sum().values,
        'Missing_Percentage': (df.isnull().sum().values / len(df) * 100)
    })
    
    missing = missing[missing['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)
    
    return missing

def get_data_quality_summary(df):
    """
    Obtiene resumen de calidad de datos.
    
    Args:
        df: DataFrame
    
    Returns:
        DataFrame con métricas de calidad
    """
    quality_metrics = []
    
    for col in df.columns:
        metric = {
            'Variable': col,
            'Type': str(df[col].dtype),
            'Missing': df[col].isnull().sum(),
            'Missing_%': (df[col].isnull().sum() / len(df) * 100),
            'Unique': df[col].nunique(),
            'Completeness_%': ((len(df) - df[col].isnull().sum()) / len(df) * 100)
        }
        
        if pd.api.types.is_numeric_dtype(df[col]):
            # Detectar outliers
            data_clean = df[col].dropna()
            if len(data_clean) > 0:
                Q1 = data_clean.quantile(0.25)
                Q3 = data_clean.quantile(0.75)
                IQR = Q3 - Q1
                outliers = ((data_clean < (Q1 - 1.5 * IQR)) | (data_clean > (Q3 + 1.5 * IQR))).sum()
                metric['Outliers_IQR'] = outliers
                metric['Outliers_%'] = (outliers / len(data_clean) * 100)
            else:
                metric['Outliers_IQR'] = 0
                metric['Outliers_%'] = 0
        else:
            metric['Outliers_IQR'] = 'N/A'
            metric['Outliers_%'] = 'N/A'
        
        quality_metrics.append(metric)
    
    return pd.DataFrame(quality_metrics)

def detect_outliers_in_dataset(df, numeric_columns=None, method='iqr', threshold=1.5):
    """
    Detecta outliers en múltiples columnas del dataset.
    
    Args:
        df: DataFrame
        numeric_columns: Lista de columnas numéricas a analizar (None = todas)
        method: 'iqr' o 'zscore'
        threshold: Umbral para detección
    
    Returns:
        DataFrame con información de outliers por variable
    """
    if numeric_columns is None:
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    outlier_summary = []
    
    for col in numeric_columns:
        data = df[col].dropna()
        
        if len(data) == 0:
            continue
        
        if method == 'iqr':
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            outliers = ((data < lower_bound) | (data > upper_bound)).sum()
        
        elif method == 'zscore':
            z_scores = np.abs((data - data.mean()) / data.std())
            outliers = (z_scores > threshold).sum()
        
        else:
            raise ValueError("method debe ser 'iqr' o 'zscore'")
        
        outlier_summary.append({
            'Variable': col,
            'Total_Values': len(data),
            'Outliers': outliers,
            'Outliers_%': (outliers / len(data) * 100),
            'Method': method.upper(),
            'Threshold': threshold
        })
    
    return pd.DataFrame(outlier_summary)

def get_class_distribution(df, target_col):
    """
    Obtiene distribución de clases de la variable objetivo.
    
    Args:
        df: DataFrame
        target_col: Nombre de la columna objetivo
    
    Returns:
        DataFrame con distribución de clases
    """
    if target_col not in df.columns:
        raise ValueError(f"La columna '{target_col}' no existe en el dataset")
    
    distribution = df[target_col].value_counts().reset_index()
    distribution.columns = ['Class', 'Count']
    distribution['Percentage'] = (distribution['Count'] / distribution['Count'].sum() * 100)
    
    return distribution

def check_class_imbalance(df, target_col, threshold=0.3):
    """
    Verifica si hay desbalance en las clases.
    
    Args:
        df: DataFrame
        target_col: Nombre de la columna objetivo
        threshold: Umbral de desbalance (default 0.3)
    
    Returns:
        Tupla (hay_desbalance, ratio_minimo, clase_minoritaria)
    """
    distribution = df[target_col].value_counts()
    max_count = distribution.max()
    min_count = distribution.min()
    
    ratio = min_count / max_count
    minority_class = distribution.idxmin()
    
    is_imbalanced = ratio < threshold
    
    return is_imbalanced, ratio, minority_class

def prepare_features_target(df, target_col, feature_cols=None, exclude_cols=None):
    """
    Prepara features y target para modelado.
    
    Args:
        df: DataFrame
        target_col: Nombre de la columna objetivo
        feature_cols: Lista de columnas a usar como features (None = todas excepto target)
        exclude_cols: Lista de columnas a excluir
    
    Returns:
        Tupla (X, y) con features y target
    """
    if target_col not in df.columns:
        raise ValueError(f"La columna objetivo '{target_col}' no existe")
    
    # Obtener features
    if feature_cols is None:
        feature_cols = [col for col in df.columns if col != target_col]
    
    # Excluir columnas adicionales
    if exclude_cols is not None:
        feature_cols = [col for col in feature_cols if col not in exclude_cols]
    
    # Verificar que todas las columnas existan
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Las siguientes columnas no existen: {missing_cols}")
    
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    return X, y

def convert_categorical_to_numeric(df, categorical_cols=None):
    """
    Convierte variables categóricas a numéricas usando Label Encoding.
    
    Args:
        df: DataFrame
        categorical_cols: Lista de columnas categóricas (None = auto-detectar)
    
    Returns:
        DataFrame con variables convertidas y diccionario de mappings
    """
    from sklearn.preprocessing import LabelEncoder
    
    df_encoded = df.copy()
    encoders = {}
    
    if categorical_cols is None:
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    
    return df_encoded, encoders

def get_correlation_matrix(df, numeric_cols=None, method='pearson'):
    """
    Calcula matriz de correlación.
    
    Args:
        df: DataFrame
        numeric_cols: Lista de columnas numéricas (None = todas)
        method: Método de correlación ('pearson', 'spearman', 'kendall')
    
    Returns:
        Matriz de correlación
    """
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    correlation_matrix = df[numeric_cols].corr(method=method)
    
    return correlation_matrix

def find_high_correlations(correlation_matrix, threshold=0.8):
    """
    Encuentra pares de variables con alta correlación.
    
    Args:
        correlation_matrix: Matriz de correlación
        threshold: Umbral de correlación
    
    Returns:
        DataFrame con pares de variables altamente correlacionadas
    """
    high_corr = []
    
    # Obtener índices de correlaciones altas (excluyendo diagonal)
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            if abs(correlation_matrix.iloc[i, j]) >= threshold:
                high_corr.append({
                    'Variable_1': correlation_matrix.columns[i],
                    'Variable_2': correlation_matrix.columns[j],
                    'Correlation': correlation_matrix.iloc[i, j]
                })
    
    return pd.DataFrame(high_corr).sort_values('Correlation', ascending=False, key=abs)
