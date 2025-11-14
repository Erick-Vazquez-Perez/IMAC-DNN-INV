"""
Módulo para definición y entrenamiento de modelos de ML.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import time
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    """Clase para entrenar y gestionar modelos."""
    
    def __init__(self):
        self.models = {}
        self.training_history = {}
        self.training_times = {}
    
    def train_random_forest(self, X_train, y_train, X_val=None, y_val=None, 
                           n_estimators=200, max_depth=20, min_samples_split=2,
                           min_samples_leaf=1, class_weight='balanced', 
                           random_state=42, cv_folds=None):
        """
        Entrena modelo Random Forest.
        
        Args:
            X_train: Features de entrenamiento
            y_train: Target de entrenamiento
            X_val: Features de validación (opcional)
            y_val: Target de validación (opcional)
            Hiperparámetros del modelo
            cv_folds: Número de folds para validación cruzada (None = sin CV)
        
        Returns:
            Modelo entrenado y métricas
        """
        start_time = time.time()
        
        # Crear modelo
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth if max_depth != 0 else None,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight if class_weight != 'none' else None,
            random_state=random_state,
            n_jobs=-1
        )
        
        # Entrenar
        model.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        
        # Métricas
        train_score = model.score(X_train, y_train)
        metrics = {
            'train_accuracy': train_score,
            'training_time': training_time,
            'n_features': X_train.shape[1],
            'n_samples_train': len(X_train)
        }
        
        if X_val is not None and y_val is not None:
            val_score = model.score(X_val, y_val)
            metrics['val_accuracy'] = val_score
        
        # Validación cruzada
        if cv_folds is not None:
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds)
            metrics['cv_mean'] = cv_scores.mean()
            metrics['cv_std'] = cv_scores.std()
        
        # Guardar modelo
        self.models['random_forest'] = model
        self.training_times['random_forest'] = training_time
        self.training_history['random_forest'] = metrics
        
        return model, metrics
    
    def train_svm(self, X_train, y_train, X_val=None, y_val=None,
                  kernel='rbf', C=1.0, gamma='scale', class_weight='balanced',
                  random_state=42, cv_folds=None):
        """
        Entrena modelo SVM.
        
        Args:
            X_train: Features de entrenamiento
            y_train: Target de entrenamiento
            X_val: Features de validación (opcional)
            y_val: Target de validación (opcional)
            Hiperparámetros del modelo
            cv_folds: Número de folds para validación cruzada
        
        Returns:
            Modelo entrenado y métricas
        """
        start_time = time.time()
        
        # Crear modelo
        model = SVC(
            kernel=kernel,
            C=C,
            gamma=gamma,
            class_weight=class_weight if class_weight != 'none' else None,
            random_state=random_state,
            probability=True  # Para obtener probabilidades
        )
        
        # Entrenar
        model.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        
        # Métricas
        train_score = model.score(X_train, y_train)
        metrics = {
            'train_accuracy': train_score,
            'training_time': training_time,
            'n_features': X_train.shape[1],
            'n_samples_train': len(X_train)
        }
        
        if X_val is not None and y_val is not None:
            val_score = model.score(X_val, y_val)
            metrics['val_accuracy'] = val_score
        
        # Validación cruzada
        if cv_folds is not None:
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds)
            metrics['cv_mean'] = cv_scores.mean()
            metrics['cv_std'] = cv_scores.std()
        
        # Guardar modelo
        self.models['svm'] = model
        self.training_times['svm'] = training_time
        self.training_history['svm'] = metrics
        
        return model, metrics
    
    def train_dnn(self, X_train, y_train, X_val, y_val, n_classes,
                  hidden_layers=[128, 64, 32], activation='relu', dropout_rate=0.3,
                  learning_rate=0.001, batch_size=32, epochs=50, 
                  early_stopping_patience=10, random_state=42):
        """
        Entrena Deep Neural Network.
        
        Args:
            X_train: Features de entrenamiento
            y_train: Target de entrenamiento
            X_val: Features de validación
            y_val: Target de validación
            n_classes: Número de clases
            Hiperparámetros del modelo
        
        Returns:
            Modelo entrenado y historial de entrenamiento
        """
        # Set seed
        tf.random.set_seed(random_state)
        np.random.seed(random_state)
        
        start_time = time.time()
        
        # Construir modelo
        model = keras.Sequential()
        
        # Input layer
        model.add(layers.Input(shape=(X_train.shape[1],)))
        
        # Hidden layers
        for i, units in enumerate(hidden_layers):
            model.add(layers.Dense(units, activation=activation, name=f'hidden_{i+1}'))
            model.add(layers.Dropout(dropout_rate, name=f'dropout_{i+1}'))
        
        # Output layer
        model.add(layers.Dense(n_classes, activation='softmax', name='output'))
        
        # Compilar
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks
        early_stop = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        )
        
        # Entrenar
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            batch_size=batch_size,
            epochs=epochs,
            callbacks=[early_stop, reduce_lr],
            verbose=0
        )
        
        training_time = time.time() - start_time
        
        # Métricas
        train_loss, train_accuracy = model.evaluate(X_train, y_train, verbose=0)
        val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
        
        metrics = {
            'train_accuracy': train_accuracy,
            'train_loss': train_loss,
            'val_accuracy': val_accuracy,
            'val_loss': val_loss,
            'training_time': training_time,
            'n_features': X_train.shape[1],
            'n_samples_train': len(X_train),
            'epochs_trained': len(history.history['loss'])
        }
        
        # Guardar modelo e historial
        self.models['dnn'] = model
        self.training_times['dnn'] = training_time
        self.training_history['dnn'] = {
            'metrics': metrics,
            'history': history.history
        }
        
        return model, history.history, metrics
    
    def get_model(self, model_name):
        """Obtiene modelo entrenado por nombre."""
        if model_name not in self.models:
            raise ValueError(f"Modelo '{model_name}' no encontrado. Modelos disponibles: {list(self.models.keys())}")
        return self.models[model_name]
    
    def get_training_summary(self):
        """Obtiene resumen de entrenamiento de todos los modelos."""
        summary = []
        
        for model_name in self.models.keys():
            info = {
                'Model': model_name,
                'Training_Time': self.training_times.get(model_name, 0)
            }
            
            if model_name in self.training_history:
                history = self.training_history[model_name]
                if model_name == 'dnn':
                    info.update(history['metrics'])
                else:
                    info.update(history)
            
            summary.append(info)
        
        return pd.DataFrame(summary)

def build_dnn_model(input_dim, n_classes, hidden_layers=[128, 64, 32], 
                   activation='relu', dropout_rate=0.3, learning_rate=0.001):
    """
    Construye un modelo DNN personalizado.
    
    Args:
        input_dim: Dimensión de entrada
        n_classes: Número de clases
        hidden_layers: Lista con número de neuronas por capa
        activation: Función de activación
        dropout_rate: Tasa de dropout
        learning_rate: Tasa de aprendizaje
    
    Returns:
        Modelo compilado
    """
    model = keras.Sequential()
    
    # Input layer
    model.add(layers.Input(shape=(input_dim,)))
    
    # Hidden layers
    for i, units in enumerate(hidden_layers):
        model.add(layers.Dense(units, activation=activation))
        model.add(layers.Dropout(dropout_rate))
    
    # Output layer
    model.add(layers.Dense(n_classes, activation='softmax'))
    
    # Compilar
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def get_feature_importance(model, feature_names, model_type='random_forest'):
    """
    Obtiene importancia de features para modelos que lo soporten.
    
    Args:
        model: Modelo entrenado
        feature_names: Lista de nombres de features
        model_type: Tipo de modelo
    
    Returns:
        DataFrame con importancia de features
    """
    if model_type == 'random_forest':
        importances = model.feature_importances_
        
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        return importance_df
    
    elif model_type == 'svm':
        # SVM no tiene feature importance directa
        return None
    
    elif model_type == 'dnn':
        # Para DNN se podría usar técnicas como permutation importance
        return None
    
    else:
        return None

def save_keras_model(model, filepath):
    """Guarda modelo de Keras."""
    model.save(filepath)

def load_keras_model(filepath):
    """Carga modelo de Keras."""
    return keras.models.load_model(filepath)
