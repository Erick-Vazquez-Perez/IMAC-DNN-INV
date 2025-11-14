"""
Módulo para preprocesamiento de datos.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """Clase para preprocesamiento de datos."""
    
    def __init__(self):
        self.scaler = None
        self.imputer = None
        self.label_encoders = {}
        self.feature_names = None
        self.preprocessing_steps = []
        
    def handle_missing_values(self, X, strategy='median'):
        """
        Maneja valores faltantes.
        
        Args:
            X: DataFrame con features
            strategy: 'drop', 'median', 'mean', 'most_frequent', 'mice'
        
        Returns:
            DataFrame sin valores faltantes
        """
        X_processed = X.copy()
        
        if strategy == 'drop':
            X_processed = X_processed.dropna()
            self.preprocessing_steps.append(f"Valores faltantes: Eliminadas {len(X) - len(X_processed)} filas")
        
        elif strategy in ['median', 'mean', 'most_frequent']:
            # Separar columnas numéricas y categóricas
            numeric_cols = X_processed.select_dtypes(include=[np.number]).columns
            categorical_cols = X_processed.select_dtypes(include=['object', 'category']).columns
            
            # Imputar numéricas
            if len(numeric_cols) > 0:
                num_strategy = strategy if strategy != 'most_frequent' else 'median'
                self.imputer_numeric = SimpleImputer(strategy=num_strategy)
                X_processed[numeric_cols] = self.imputer_numeric.fit_transform(X_processed[numeric_cols])
            
            # Imputar categóricas
            if len(categorical_cols) > 0:
                self.imputer_categorical = SimpleImputer(strategy='most_frequent')
                X_processed[categorical_cols] = self.imputer_categorical.fit_transform(X_processed[categorical_cols])
            
            self.preprocessing_steps.append(f"Valores faltantes: Imputación con {strategy}")
        
        elif strategy == 'mice':
            from sklearn.experimental import enable_iterative_imputer
            from sklearn.impute import IterativeImputer
            
            # Solo para columnas numéricas
            numeric_cols = X_processed.select_dtypes(include=[np.number]).columns
            
            if len(numeric_cols) > 0:
                self.imputer = IterativeImputer(random_state=42, max_iter=10)
                X_processed[numeric_cols] = self.imputer.fit_transform(X_processed[numeric_cols])
            
            # Categóricas con most_frequent
            categorical_cols = X_processed.select_dtypes(include=['object', 'category']).columns
            if len(categorical_cols) > 0:
                self.imputer_categorical = SimpleImputer(strategy='most_frequent')
                X_processed[categorical_cols] = self.imputer_categorical.fit_transform(X_processed[categorical_cols])
            
            self.preprocessing_steps.append("Valores faltantes: Imputación MICE")
        
        return X_processed
    
    def handle_outliers(self, X, strategy='keep', columns=None):
        """
        Maneja outliers en columnas numéricas.
        
        Args:
            X: DataFrame con features
            strategy: 'keep', 'remove', 'winsorize'
            columns: Lista de columnas a procesar (None = todas numéricas)
        
        Returns:
            DataFrame procesado
        """
        X_processed = X.copy()
        
        if columns is None:
            columns = X_processed.select_dtypes(include=[np.number]).columns.tolist()
        
        if strategy == 'keep':
            self.preprocessing_steps.append("Outliers: Mantenidos")
            return X_processed
        
        elif strategy == 'remove':
            # Remover outliers usando IQR
            for col in columns:
                if col in X_processed.columns:
                    Q1 = X_processed[col].quantile(0.25)
                    Q3 = X_processed[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    
                    mask = (X_processed[col] >= lower_bound) & (X_processed[col] <= upper_bound)
                    X_processed = X_processed[mask]
            
            self.preprocessing_steps.append(f"Outliers: Eliminados (IQR), {len(X) - len(X_processed)} filas removidas")
        
        elif strategy == 'winsorize':
            from scipy.stats import mstats
            
            for col in columns:
                if col in X_processed.columns:
                    X_processed[col] = mstats.winsorize(X_processed[col], limits=[0.05, 0.05])
            
            self.preprocessing_steps.append("Outliers: Winsorización (5%)")
        
        return X_processed
    
    def scale_features(self, X, method='standard'):
        """
        Escala features numéricas.
        
        Args:
            X: DataFrame con features
            method: 'standard', 'minmax', 'robust', 'none'
        
        Returns:
            DataFrame escalado
        """
        if method == 'none':
            self.preprocessing_steps.append("Escalamiento: Ninguno")
            return X
        
        X_processed = X.copy()
        numeric_cols = X_processed.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) == 0:
            return X_processed
        
        if method == 'standard':
            self.scaler = StandardScaler()
        elif method == 'minmax':
            self.scaler = MinMaxScaler()
        elif method == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Método de escalamiento '{method}' no reconocido")
        
        X_processed[numeric_cols] = self.scaler.fit_transform(X_processed[numeric_cols])
        self.preprocessing_steps.append(f"Escalamiento: {method}")
        
        return X_processed
    
    def encode_categorical(self, X, encoding='label'):
        """
        Codifica variables categóricas.
        
        Args:
            X: DataFrame con features
            encoding: 'label' o 'onehot'
        
        Returns:
            DataFrame codificado
        """
        X_processed = X.copy()
        categorical_cols = X_processed.select_dtypes(include=['object', 'category']).columns.tolist()
        
        if len(categorical_cols) == 0:
            return X_processed
        
        if encoding == 'label':
            for col in categorical_cols:
                le = LabelEncoder()
                X_processed[col] = le.fit_transform(X_processed[col].astype(str))
                self.label_encoders[col] = le
            
            self.preprocessing_steps.append(f"Codificación: Label Encoding ({len(categorical_cols)} variables)")
        
        elif encoding == 'onehot':
            X_processed = pd.get_dummies(X_processed, columns=categorical_cols, drop_first=True)
            self.preprocessing_steps.append(f"Codificación: One-Hot Encoding ({len(categorical_cols)} variables)")
        
        return X_processed
    
    def balance_classes(self, X, y, method='none', random_state=42):
        """
        Balancea clases usando técnicas de oversampling o undersampling.
        
        Args:
            X: Features
            y: Target
            method: 'none', 'smote', 'random_over', 'random_under'
            random_state: Semilla aleatoria
        
        Returns:
            Tupla (X_balanced, y_balanced)
        """
        if method == 'none':
            self.preprocessing_steps.append("Balanceo: Ninguno")
            return X, y
        
        # Verificar que solo haya valores numéricos
        if not all(X.dtypes.apply(lambda x: np.issubdtype(x, np.number))):
            raise ValueError("SMOTE requiere que todas las features sean numéricas. Codifique variables categóricas primero.")
        
        if method == 'smote':
            sampler = SMOTE(random_state=random_state, k_neighbors=5)
            self.preprocessing_steps.append("Balanceo: SMOTE")
        
        elif method == 'random_over':
            sampler = RandomOverSampler(random_state=random_state)
            self.preprocessing_steps.append("Balanceo: Random Oversampling")
        
        elif method == 'random_under':
            sampler = RandomUnderSampler(random_state=random_state)
            self.preprocessing_steps.append("Balanceo: Random Undersampling")
        
        else:
            raise ValueError(f"Método de balanceo '{method}' no reconocido")
        
        try:
            X_balanced, y_balanced = sampler.fit_resample(X, y)
            return X_balanced, y_balanced
        except Exception as e:
            print(f"Error en balanceo: {str(e)}")
            self.preprocessing_steps.append(f"Balanceo: Error - {str(e)}")
            return X, y
    
    def fit_transform(self, X, y=None, missing_strategy='median', outlier_strategy='keep',
                     scale_method='standard', balance_method='none'):
        """
        Aplica todas las transformaciones de preprocesamiento.
        
        Args:
            X: Features
            y: Target (opcional, necesario para balanceo)
            missing_strategy: Estrategia para valores faltantes
            outlier_strategy: Estrategia para outliers
            scale_method: Método de escalamiento
            balance_method: Método de balanceo
        
        Returns:
            X_processed (y y_processed si se provee y)
        """
        self.feature_names = X.columns.tolist()
        
        # 1. Manejar valores faltantes
        X_processed = self.handle_missing_values(X, strategy=missing_strategy)
        
        # 2. Codificar categóricas
        X_processed = self.encode_categorical(X_processed, encoding='label')
        
        # 3. Manejar outliers
        numeric_cols = X_processed.select_dtypes(include=[np.number]).columns.tolist()
        X_processed = self.handle_outliers(X_processed, strategy=outlier_strategy, columns=numeric_cols)
        
        # 4. Escalar features
        X_processed = self.scale_features(X_processed, method=scale_method)
        
        # 5. Balancear clases (si se provee y)
        if y is not None and balance_method != 'none':
            # Alinear índices después de posible eliminación de outliers
            y_aligned = y.loc[X_processed.index]
            X_processed, y_processed = self.balance_classes(X_processed, y_aligned, method=balance_method)
            return X_processed, y_processed
        
        return X_processed if y is None else (X_processed, y.loc[X_processed.index])
    
    def transform(self, X):
        """
        Aplica transformaciones ya ajustadas a nuevos datos.
        
        Args:
            X: Features a transformar
        
        Returns:
            X_transformed
        """
        X_processed = X.copy()
        
        # Aplicar imputer si existe
        if hasattr(self, 'imputer_numeric'):
            numeric_cols = X_processed.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                X_processed[numeric_cols] = self.imputer_numeric.transform(X_processed[numeric_cols])
        
        if hasattr(self, 'imputer_categorical'):
            categorical_cols = X_processed.select_dtypes(include=['object', 'category']).columns
            if len(categorical_cols) > 0:
                X_processed[categorical_cols] = self.imputer_categorical.transform(X_processed[categorical_cols])
        
        # Aplicar label encoders
        for col, le in self.label_encoders.items():
            if col in X_processed.columns:
                X_processed[col] = le.transform(X_processed[col].astype(str))
        
        # Aplicar scaler si existe
        if self.scaler is not None:
            numeric_cols = X_processed.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) > 0:
                X_processed[numeric_cols] = self.scaler.transform(X_processed[numeric_cols])
        
        return X_processed
    
    def get_preprocessing_summary(self):
        """
        Obtiene resumen de pasos de preprocesamiento aplicados.
        
        Returns:
            Lista de strings con los pasos aplicados
        """
        return self.preprocessing_steps

def prepare_data_for_modeling(df, target_col, exclude_cols=None, 
                              missing_strategy='median', outlier_strategy='keep',
                              scale_method='standard', balance_method='none',
                              test_size=0.15, val_size=0.15, random_state=42):
    """
    Función completa para preparar datos para modelado.
    
    Args:
        df: DataFrame completo
        target_col: Nombre de la columna objetivo
        exclude_cols: Columnas a excluir de features
        missing_strategy: Estrategia para valores faltantes
        outlier_strategy: Estrategia para outliers
        scale_method: Método de escalamiento
        balance_method: Método de balanceo
        test_size: Proporción de datos de test
        val_size: Proporción de datos de validación
        random_state: Semilla aleatoria
    
    Returns:
        Diccionario con datasets procesados y metadatos
    """
    from sklearn.model_selection import train_test_split
    
    # Preparar X e y
    if exclude_cols is None:
        exclude_cols = []
    
    feature_cols = [col for col in df.columns if col != target_col and col not in exclude_cols]
    
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    # Codificar target si es categórico
    if y.dtype == 'object' or y.dtype.name == 'category':
        le_target = LabelEncoder()
        y_encoded = le_target.fit_transform(y)
        y_series = pd.Series(y_encoded, index=y.index)
    else:
        le_target = None
        y_series = y
    
    # División train, val, test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y_series, test_size=test_size, random_state=random_state, stratify=y_series
    )
    
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=y_temp
    )
    
    # Preprocesar
    preprocessor = DataPreprocessor()
    
    X_train_processed, y_train_processed = preprocessor.fit_transform(
        X_train, y_train,
        missing_strategy=missing_strategy,
        outlier_strategy=outlier_strategy,
        scale_method=scale_method,
        balance_method=balance_method
    )
    
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    
    # Preparar resultado
    result = {
        'X_train': X_train_processed,
        'X_val': X_val_processed,
        'X_test': X_test_processed,
        'y_train': y_train_processed,
        'y_val': y_val.loc[X_val_processed.index] if isinstance(X_val_processed, pd.DataFrame) else y_val,
        'y_test': y_test.loc[X_test_processed.index] if isinstance(X_test_processed, pd.DataFrame) else y_test,
        'preprocessor': preprocessor,
        'label_encoder_target': le_target,
        'feature_names': feature_cols,
        'target_name': target_col,
        'preprocessing_steps': preprocessor.get_preprocessing_summary()
    }
    
    return result
