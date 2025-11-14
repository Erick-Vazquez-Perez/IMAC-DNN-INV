"""
Página de Preprocesamiento y Entrenamiento de Modelos.
"""
import streamlit as st
import pandas as pd
import numpy as np
import time
import config
import preprocessing
import models
import utils
import data_loader

def show_training_page():
    """Muestra la página de entrenamiento."""
    st.title("Preprocesamiento y Entrenamiento de Modelos")
    st.write("Configure y entrene modelos de Machine Learning")
    
    # Verificar datos cargados
    if 'data' not in st.session_state or st.session_state.data is None:
        st.warning("Por favor, carga un dataset primero en la página de EDA")
        
        uploaded_file = st.file_uploader("O carga datos aquí", type=['csv', 'xlsx', 'xls'])
        if uploaded_file is not None:
            df = data_loader.load_data(uploaded_file)
            if df is not None:
                st.session_state.data = df
                st.success("Datos cargados")
                st.rerun()
        return
    
    df = st.session_state.data
    
    # Tabs
    tab1, tab2, tab3 = st.tabs([
        "Configuración de Preprocesamiento",
        "Configuración de Modelos",
        "Entrenamiento y Resultados"
    ])
    
    with tab1:
        configure_preprocessing(df)
    
    with tab2:
        configure_models()
    
    with tab3:
        train_models()

def configure_preprocessing(df):
    """Configura opciones de preprocesamiento."""
    st.header("Configuración de Preprocesamiento")
    
    # Validar estructura
    is_valid, errors, warnings = data_loader.validate_dataset_structure(df)
    
    if not is_valid:
        st.error("Errores en la estructura del dataset:")
        for error in errors:
            st.error(f"- {error}")
        return
    
    if len(warnings) > 0:
        with st.expander("Advertencias de validación"):
            for warning in warnings:
                st.warning(f"- {warning}")
    
    st.success("Estructura del dataset validada correctamente")
    
    # Selección de features
    st.subheader("Selección de Features")
    
    # Columnas a excluir
    exclude_options = ['patient_id', 'processing_date', 'diag_date', 'operator_id']
    exclude_cols = st.multiselect(
        "Columnas a excluir del entrenamiento",
        [col for col in exclude_options if col in df.columns],
        default=[col for col in exclude_options if col in df.columns]
    )
    
    st.session_state.exclude_cols = exclude_cols
    
    # Configuración de preprocesamiento
    st.subheader("Opciones de Preprocesamiento")
    
    col1, col2 = st.columns(2)
    
    with col1:
        missing_strategy = st.selectbox(
            "Manejo de valores faltantes",
            ['median', 'mean', 'most_frequent', 'mice'],
            help=config.HELP_MESSAGES['missing_values']
        )
        
        outlier_strategy = st.selectbox(
            "Manejo de outliers",
            ['keep', 'remove', 'winsorize'],
            help=config.HELP_MESSAGES['outliers']
        )
    
    with col2:
        scale_method = st.selectbox(
            "Método de normalización",
            ['standard', 'minmax', 'robust', 'none'],
            help=config.HELP_MESSAGES['normalization']
        )
        
        balance_method = st.selectbox(
            "Método de balanceo de clases",
            ['none', 'smote', 'random_over', 'random_under'],
            help=config.HELP_MESSAGES['imbalance']
        )
    
    # División de datos
    st.subheader("División de Datos")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        train_size = st.slider("Entrenamiento (%)", 50, 85, 70) / 100
    with col2:
        val_size = st.slider("Validación (%)", 5, 25, 15) / 100
    with col3:
        test_size = 1 - train_size - val_size
        st.metric("Test (%)", f"{test_size*100:.0f}")
    
    # Guardar configuración
    st.session_state.preprocessing_config = {
        'missing_strategy': missing_strategy,
        'outlier_strategy': outlier_strategy,
        'scale_method': scale_method,
        'balance_method': balance_method,
        'train_size': train_size,
        'val_size': val_size,
        'test_size': test_size
    }
    
    # Botón de preprocesamiento
    if st.button("Ejecutar Preprocesamiento", type="primary"):
        with st.spinner("Preprocesando datos..."):
            try:
                # Preparar datos
                result = preprocessing.prepare_data_for_modeling(
                    df,
                    target_col=config.TARGET_VAR,
                    exclude_cols=exclude_cols + [config.TARGET_VAR],
                    missing_strategy=missing_strategy,
                    outlier_strategy=outlier_strategy,
                    scale_method=scale_method,
                    balance_method=balance_method,
                    test_size=test_size,
                    val_size=val_size,
                    random_state=42
                )
                
                st.session_state.processed_data = result
                st.success("Preprocesamiento completado exitosamente")
                
                # Mostrar resumen
                st.subheader("Resumen de Preprocesamiento")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Train Samples", len(result['X_train']))
                with col2:
                    st.metric("Val Samples", len(result['X_val']))
                with col3:
                    st.metric("Test Samples", len(result['X_test']))
                
                st.write("**Pasos aplicados:**")
                for step in result['preprocessing_steps']:
                    st.write(f"- {step}")
                
                # Distribución de clases
                st.subheader("Distribución de Clases por Conjunto")
                
                train_dist = pd.Series(result['y_train']).value_counts().sort_index()
                val_dist = pd.Series(result['y_val']).value_counts().sort_index()
                test_dist = pd.Series(result['y_test']).value_counts().sort_index()
                
                dist_df = pd.DataFrame({
                    'Train': train_dist,
                    'Validation': val_dist,
                    'Test': test_dist
                })
                
                st.dataframe(dist_df, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error en preprocesamiento: {str(e)}")
                st.exception(e)

def configure_models():
    """Configura hiperparámetros de modelos."""
    st.header("Configuración de Modelos")
    
    # Selección de modelos
    st.subheader("Seleccionar Modelos a Entrenar")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        train_rf = st.checkbox("Random Forest", value=True)
    with col2:
        train_svm = st.checkbox("Support Vector Machine", value=True)
    with col3:
        train_dnn = st.checkbox("Deep Neural Network", value=True)
    
    st.session_state.models_to_train = {
        'random_forest': train_rf,
        'svm': train_svm,
        'dnn': train_dnn
    }
    
    # Configuración por modelo
    model_configs = {}
    
    if train_rf:
        with st.expander("Configuración Random Forest"):
            use_default_rf = st.checkbox("Usar configuración por defecto", value=True, key='rf_default')
            
            if not use_default_rf:
                col1, col2 = st.columns(2)
                with col1:
                    n_estimators = st.slider("Número de árboles", 100, 500, 200)
                    max_depth = st.slider("Profundidad máxima", 0, 50, 20, help="0 = sin límite")
                    min_samples_split = st.slider("Min muestras para split", 2, 10, 2)
                with col2:
                    min_samples_leaf = st.slider("Min muestras en hoja", 1, 5, 1)
                    class_weight = st.selectbox("Ponderación de clases", ['balanced', 'none'])
                    cv_folds = st.selectbox("Validación cruzada", [None, 5, 10])
                
                model_configs['random_forest'] = {
                    'n_estimators': n_estimators,
                    'max_depth': max_depth,
                    'min_samples_split': min_samples_split,
                    'min_samples_leaf': min_samples_leaf,
                    'class_weight': class_weight,
                    'cv_folds': cv_folds
                }
            else:
                model_configs['random_forest'] = config.DEFAULT_HYPERPARAMS['random_forest'].copy()
                model_configs['random_forest']['cv_folds'] = None
    
    if train_svm:
        with st.expander("Configuración SVM"):
            use_default_svm = st.checkbox("Usar configuración por defecto", value=True, key='svm_default')
            
            if not use_default_svm:
                col1, col2 = st.columns(2)
                with col1:
                    kernel = st.selectbox("Kernel", ['rbf', 'linear', 'poly'])
                    C = st.slider("Parámetro C", 0.1, 100.0, 1.0, step=0.1)
                with col2:
                    gamma = st.selectbox("Gamma", ['scale', 'auto'])
                    class_weight = st.selectbox("Ponderación de clases", ['balanced', 'none'], key='svm_weight')
                    cv_folds = st.selectbox("Validación cruzada", [None, 5, 10], key='svm_cv')
                
                model_configs['svm'] = {
                    'kernel': kernel,
                    'C': C,
                    'gamma': gamma,
                    'class_weight': class_weight,
                    'cv_folds': cv_folds
                }
            else:
                model_configs['svm'] = config.DEFAULT_HYPERPARAMS['svm'].copy()
                model_configs['svm']['cv_folds'] = None
    
    if train_dnn:
        with st.expander("Configuración Deep Neural Network"):
            use_default_dnn = st.checkbox("Usar configuración por defecto", value=True, key='dnn_default')
            
            if not use_default_dnn:
                col1, col2 = st.columns(2)
                with col1:
                    n_layers = st.slider("Número de capas ocultas", 2, 5, 3)
                    neurons_layer1 = st.slider("Neuronas capa 1", 32, 256, 128)
                    neurons_layer2 = st.slider("Neuronas capa 2", 16, 128, 64)
                    neurons_layer3 = st.slider("Neuronas capa 3", 8, 64, 32) if n_layers >= 3 else 0
                    
                    hidden_layers = [neurons_layer1, neurons_layer2]
                    if n_layers >= 3:
                        hidden_layers.append(neurons_layer3)
                    if n_layers >= 4:
                        hidden_layers.append(st.slider("Neuronas capa 4", 8, 32, 16))
                    if n_layers >= 5:
                        hidden_layers.append(st.slider("Neuronas capa 5", 4, 16, 8))
                
                with col2:
                    activation = st.selectbox("Función de activación", ['relu', 'tanh', 'sigmoid'])
                    dropout_rate = st.slider("Dropout rate", 0.1, 0.5, 0.3, step=0.05)
                    learning_rate = st.select_slider("Learning rate", 
                                                     options=[0.0001, 0.0005, 0.001, 0.005, 0.01],
                                                     value=0.001)
                    batch_size = st.selectbox("Batch size", [16, 32, 64, 128], index=1)
                    epochs = st.slider("Epochs", 20, 200, 50)
                    patience = st.slider("Early stopping patience", 5, 20, 10)
                
                model_configs['dnn'] = {
                    'hidden_layers': hidden_layers,
                    'activation': activation,
                    'dropout_rate': dropout_rate,
                    'learning_rate': learning_rate,
                    'batch_size': batch_size,
                    'epochs': epochs,
                    'early_stopping_patience': patience
                }
            else:
                model_configs['dnn'] = config.DEFAULT_HYPERPARAMS['dnn'].copy()
    
    st.session_state.model_configs = model_configs

def train_models():
    """Entrena los modelos seleccionados."""
    st.header("Entrenamiento de Modelos")
    
    # Verificar datos preprocesados
    if 'processed_data' not in st.session_state:
        st.warning("Primero debes ejecutar el preprocesamiento en la pestaña de Configuración")
        return
    
    if 'models_to_train' not in st.session_state:
        st.warning("Configura los modelos en la pestaña de Configuración")
        return
    
    processed_data = st.session_state.processed_data
    models_to_train = st.session_state.models_to_train
    model_configs = st.session_state.get('model_configs', {})
    
    # Botón de entrenamiento
    if st.button("Iniciar Entrenamiento", type="primary"):
        trainer = models.ModelTrainer()
        trained_models = {}
        
        # Obtener número de clases
        n_classes = len(np.unique(processed_data['y_train']))
        
        # Random Forest
        if models_to_train.get('random_forest', False):
            st.subheader("Entrenando Random Forest...")
            progress_bar = st.progress(0)
            
            try:
                config_rf = model_configs.get('random_forest', config.DEFAULT_HYPERPARAMS['random_forest'])
                
                start_time = time.time()
                model_rf, metrics_rf = trainer.train_random_forest(
                    processed_data['X_train'],
                    processed_data['y_train'],
                    processed_data['X_val'],
                    processed_data['y_val'],
                    **config_rf
                )
                
                trained_models['random_forest'] = {
                    'model': model_rf,
                    'metrics': metrics_rf,
                    'config': config_rf
                }
                
                progress_bar.progress(100)
                st.success(f"Random Forest entrenado en {metrics_rf['training_time']:.2f}s")
                st.write(f"**Accuracy Train:** {metrics_rf['train_accuracy']:.4f}")
                if 'val_accuracy' in metrics_rf:
                    st.write(f"**Accuracy Val:** {metrics_rf['val_accuracy']:.4f}")
                
            except Exception as e:
                st.error(f"Error entrenando Random Forest: {str(e)}")
        
        # SVM
        if models_to_train.get('svm', False):
            st.subheader("Entrenando SVM...")
            progress_bar = st.progress(0)
            
            try:
                config_svm = model_configs.get('svm', config.DEFAULT_HYPERPARAMS['svm'])
                
                start_time = time.time()
                model_svm, metrics_svm = trainer.train_svm(
                    processed_data['X_train'],
                    processed_data['y_train'],
                    processed_data['X_val'],
                    processed_data['y_val'],
                    **config_svm
                )
                
                trained_models['svm'] = {
                    'model': model_svm,
                    'metrics': metrics_svm,
                    'config': config_svm
                }
                
                progress_bar.progress(100)
                st.success(f"SVM entrenado en {metrics_svm['training_time']:.2f}s")
                st.write(f"**Accuracy Train:** {metrics_svm['train_accuracy']:.4f}")
                if 'val_accuracy' in metrics_svm:
                    st.write(f"**Accuracy Val:** {metrics_svm['val_accuracy']:.4f}")
                
            except Exception as e:
                st.error(f"Error entrenando SVM: {str(e)}")
        
        # DNN
        if models_to_train.get('dnn', False):
            st.subheader("Entrenando Deep Neural Network...")
            
            try:
                config_dnn = model_configs.get('dnn', config.DEFAULT_HYPERPARAMS['dnn'])
                
                # Crear placeholder para progreso
                progress_text = st.empty()
                progress_bar = st.progress(0)
                
                model_dnn, history_dnn, metrics_dnn = trainer.train_dnn(
                    processed_data['X_train'],
                    processed_data['y_train'],
                    processed_data['X_val'],
                    processed_data['y_val'],
                    n_classes=n_classes,
                    **config_dnn
                )
                
                trained_models['dnn'] = {
                    'model': model_dnn,
                    'metrics': metrics_dnn,
                    'history': history_dnn,
                    'config': config_dnn
                }
                
                progress_bar.progress(100)
                st.success(f"DNN entrenado en {metrics_dnn['training_time']:.2f}s")
                st.write(f"**Accuracy Train:** {metrics_dnn['train_accuracy']:.4f}")
                st.write(f"**Accuracy Val:** {metrics_dnn['val_accuracy']:.4f}")
                st.write(f"**Epochs entrenados:** {metrics_dnn['epochs_trained']}")
                
                # Graficar historial
                import visualization
                fig = visualization.plot_training_history(history_dnn)
                st.pyplot(fig)
                
            except Exception as e:
                st.error(f"Error entrenando DNN: {str(e)}")
                st.exception(e)
        
        # Guardar modelos entrenados
        st.session_state.trained_models = trained_models
        
        # Resumen
        st.header("Resumen de Entrenamiento")
        
        summary_data = []
        for model_name, model_data in trained_models.items():
            metrics = model_data['metrics']
            row = {
                'Modelo': model_name,
                'Tiempo (s)': f"{metrics['training_time']:.2f}",
                'Train Acc': f"{metrics['train_accuracy']:.4f}"
            }
            
            if 'val_accuracy' in metrics:
                row['Val Acc'] = f"{metrics['val_accuracy']:.4f}"
            
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True)
        
        st.success("Entrenamiento completado. Ve a la página de Evaluación para analizar resultados.")
