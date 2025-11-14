"""
Funciones auxiliares para la aplicación de análisis de ML.
"""
import os
import pickle
import logging
from datetime import datetime
import pandas as pd
import numpy as np
from pathlib import Path

def setup_logging(log_dir='logs'):
    """
    Configura el sistema de logging.
    
    Args:
        log_dir: Directorio donde guardar los logs
    """
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, f'app_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

def create_directories():
    """Crea los directorios necesarios para la aplicación."""
    dirs = ['models', 'data', 'results', 'logs']
    for dir_name in dirs:
        os.makedirs(dir_name, exist_ok=True)

def save_model(model, filename, model_dir='models'):
    """
    Guarda un modelo entrenado.
    
    Args:
        model: Modelo a guardar
        filename: Nombre del archivo
        model_dir: Directorio donde guardar el modelo
    """
    os.makedirs(model_dir, exist_ok=True)
    filepath = os.path.join(model_dir, filename)
    
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    
    return filepath

def load_model(filename, model_dir='models'):
    """
    Carga un modelo guardado.
    
    Args:
        filename: Nombre del archivo
        model_dir: Directorio donde está el modelo
    
    Returns:
        Modelo cargado
    """
    filepath = os.path.join(model_dir, filename)
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"No se encontró el modelo en {filepath}")
    
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    
    return model

def get_available_models(model_dir='models'):
    """
    Obtiene lista de modelos disponibles.
    
    Args:
        model_dir: Directorio donde buscar modelos
    
    Returns:
        Lista de nombres de modelos
    """
    if not os.path.exists(model_dir):
        return []
    
    models = [f for f in os.listdir(model_dir) if f.endswith('.pkl')]
    return models

def format_number(number, decimals=2):
    """
    Formatea un número con decimales específicos.
    
    Args:
        number: Número a formatear
        decimals: Cantidad de decimales
    
    Returns:
        Número formateado
    """
    return f"{number:.{decimals}f}"

def format_percentage(number, decimals=2):
    """
    Formatea un número como porcentaje.
    
    Args:
        number: Número entre 0 y 1
        decimals: Cantidad de decimales
    
    Returns:
        Porcentaje formateado
    """
    return f"{number * 100:.{decimals}f}%"

def calculate_memory_usage(df):
    """
    Calcula el uso de memoria de un DataFrame.
    
    Args:
        df: DataFrame
    
    Returns:
        String con el uso de memoria formateado
    """
    memory_bytes = df.memory_usage(deep=True).sum()
    
    if memory_bytes < 1024:
        return f"{memory_bytes} bytes"
    elif memory_bytes < 1024**2:
        return f"{memory_bytes / 1024:.2f} KB"
    elif memory_bytes < 1024**3:
        return f"{memory_bytes / (1024**2):.2f} MB"
    else:
        return f"{memory_bytes / (1024**3):.2f} GB"

def detect_outliers_iqr(data, multiplier=1.5):
    """
    Detecta outliers usando el método IQR.
    
    Args:
        data: Serie de datos
        multiplier: Multiplicador para IQR (default 1.5)
    
    Returns:
        Array booleano con True para outliers
    """
    Q1 = data.quantile(0.25)
    Q3 = data.quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    return (data < lower_bound) | (data > upper_bound)

def detect_outliers_zscore(data, threshold=3):
    """
    Detecta outliers usando z-score.
    
    Args:
        data: Serie de datos
        threshold: Umbral de z-score (default 3)
    
    Returns:
        Array booleano con True para outliers
    """
    z_scores = np.abs((data - data.mean()) / data.std())
    return z_scores > threshold

def calculate_class_weights(y):
    """
    Calcula pesos para balancear clases.
    
    Args:
        y: Serie o array con las clases
    
    Returns:
        Diccionario con pesos por clase
    """
    from sklearn.utils.class_weight import compute_class_weight
    
    classes = np.unique(y)
    weights = compute_class_weight('balanced', classes=classes, y=y)
    
    return dict(zip(classes, weights))

def save_dataframe(df, filename, data_dir='data'):
    """
    Guarda un DataFrame.
    
    Args:
        df: DataFrame a guardar
        filename: Nombre del archivo
        data_dir: Directorio donde guardar
    
    Returns:
        Ruta del archivo guardado
    """
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, filename)
    
    if filename.endswith('.csv'):
        df.to_csv(filepath, index=False)
    elif filename.endswith('.xlsx'):
        df.to_excel(filepath, index=False)
    elif filename.endswith('.pkl'):
        df.to_pickle(filepath)
    else:
        raise ValueError("Formato no soportado. Use .csv, .xlsx o .pkl")
    
    return filepath

def load_dataframe(filename, data_dir='data'):
    """
    Carga un DataFrame.
    
    Args:
        filename: Nombre del archivo
        data_dir: Directorio donde está el archivo
    
    Returns:
        DataFrame cargado
    """
    filepath = os.path.join(data_dir, filename)
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"No se encontró el archivo en {filepath}")
    
    if filename.endswith('.csv'):
        return pd.read_csv(filepath)
    elif filename.endswith('.xlsx'):
        return pd.read_excel(filepath)
    elif filename.endswith('.pkl'):
        return pd.read_pickle(filepath)
    else:
        raise ValueError("Formato no soportado. Use .csv, .xlsx o .pkl")

def validate_dataframe_structure(df, required_columns):
    """
    Valida que un DataFrame tenga las columnas requeridas.
    
    Args:
        df: DataFrame a validar
        required_columns: Lista de columnas requeridas
    
    Returns:
        Tupla (es_valido, mensaje)
    """
    missing_columns = set(required_columns) - set(df.columns)
    
    if missing_columns:
        return False, f"Faltan las siguientes columnas: {', '.join(missing_columns)}"
    
    return True, "Estructura válida"

def get_numeric_columns(df):
    """
    Obtiene las columnas numéricas de un DataFrame.
    
    Args:
        df: DataFrame
    
    Returns:
        Lista de nombres de columnas numéricas
    """
    return df.select_dtypes(include=[np.number]).columns.tolist()

def get_categorical_columns(df):
    """
    Obtiene las columnas categóricas de un DataFrame.
    
    Args:
        df: DataFrame
    
    Returns:
        Lista de nombres de columnas categóricas
    """
    return df.select_dtypes(include=['object', 'category']).columns.tolist()

def calculate_cohen_kappa(y_true, y_pred):
    """
    Calcula el coeficiente Kappa de Cohen.
    
    Args:
        y_true: Valores verdaderos
        y_pred: Valores predichos
    
    Returns:
        Valor de Kappa
    """
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(y_true, y_pred)

def get_timestamp():
    """Retorna timestamp actual formateado."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def winsorize_data(data, limits=(0.05, 0.05)):
    """
    Aplica winsorización a los datos.
    
    Args:
        data: Serie de datos
        limits: Tupla con límites inferior y superior
    
    Returns:
        Datos winzorizados
    """
    from scipy.stats.mstats import winsorize
    return winsorize(data, limits=limits)

def create_train_val_test_split(X, y, train_size=0.7, val_size=0.15, test_size=0.15, 
                                random_state=42, stratify=True):
    """
    Crea división de datos en train, validación y test.
    
    Args:
        X: Features
        y: Target
        train_size: Proporción de entrenamiento
        val_size: Proporción de validación
        test_size: Proporción de test
        random_state: Semilla aleatoria
        stratify: Si usar estratificación
    
    Returns:
        Tupla con X_train, X_val, X_test, y_train, y_val, y_test
    """
    from sklearn.model_selection import train_test_split
    
    # Verificar que las proporciones sumen 1
    assert abs(train_size + val_size + test_size - 1.0) < 0.001, \
        "Las proporciones deben sumar 1"
    
    # Primera división: train+val vs test
    stratify_split = y if stratify else None
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_split
    )
    
    # Segunda división: train vs val
    val_size_adjusted = val_size / (train_size + val_size)
    stratify_split = y_temp if stratify else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, 
        stratify=stratify_split
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def export_results_to_excel(results_dict, filename, results_dir='results'):
    """
    Exporta diccionario de resultados a Excel con múltiples hojas.
    
    Args:
        results_dict: Diccionario con DataFrames
        filename: Nombre del archivo
        results_dir: Directorio donde guardar
    
    Returns:
        Ruta del archivo guardado
    """
    os.makedirs(results_dir, exist_ok=True)
    filepath = os.path.join(results_dir, filename)
    
    with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
        for sheet_name, df in results_dict.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    
    return filepath
