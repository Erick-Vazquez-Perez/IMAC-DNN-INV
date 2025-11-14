"""
Página de Evaluación y Resultados.
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import config
import evaluation
import visualization
import models as models_module

def show_evaluation_page():
    """Muestra la página de evaluación."""
    st.title("Evaluación y Resultados")
    st.write("Análisis detallado del rendimiento de los modelos")
    
    # Verificar modelos entrenados
    if 'trained_models' not in st.session_state or len(st.session_state.trained_models) == 0:
        st.warning("No hay modelos entrenados. Ve a la página de Entrenamiento primero.")
        return
    
    if 'processed_data' not in st.session_state:
        st.error("Datos procesados no disponibles")
        return
    
    trained_models = st.session_state.trained_models
    processed_data = st.session_state.processed_data
    
    # Obtener nombres de clases
    if processed_data['label_encoder_target'] is not None:
        class_names = processed_data['label_encoder_target'].classes_
    else:
        class_names = [f'Class_{i}' for i in range(len(np.unique(processed_data['y_test'])))]
    
    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "Evaluación Individual",
        "Comparación de Modelos",
        "Comparación con Método Tradicional",
        "Análisis de Errores"
    ])
    
    with tab1:
        show_individual_evaluation(trained_models, processed_data, class_names)
    
    with tab2:
        show_model_comparison(trained_models, processed_data, class_names)
    
    with tab3:
        show_traditional_comparison(processed_data, class_names)
    
    with tab4:
        show_error_analysis(trained_models, processed_data, class_names)

def show_individual_evaluation(trained_models, processed_data, class_names):
    """Muestra evaluación individual de modelos."""
    st.header("Evaluación Individual de Modelos")
    
    # Seleccionar modelo
    model_name = st.selectbox(
        "Seleccionar modelo a evaluar",
        list(trained_models.keys())
    )
    
    model_data = trained_models[model_name]
    model = model_data['model']
    model_type = 'keras' if model_name == 'dnn' else 'sklearn'
    
    # Evaluar en conjunto de test
    with st.spinner("Evaluando modelo..."):
        metrics = evaluation.evaluate_model(
            model,
            processed_data['X_test'],
            processed_data['y_test'],
            model_type=model_type,
            class_names=class_names
        )
    
    # Métricas generales
    st.subheader("Métricas Generales")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
    with col2:
        st.metric("Precision (Weighted)", f"{metrics['precision_weighted']:.4f}")
    with col3:
        st.metric("Recall (Weighted)", f"{metrics['recall_weighted']:.4f}")
    with col4:
        st.metric("F1-Score (Weighted)", f"{metrics['f1_weighted']:.4f}")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if metrics['auc_roc'] is not None:
            st.metric("AUC-ROC", f"{metrics['auc_roc']:.4f}")
    with col2:
        st.metric("Cohen's Kappa", f"{metrics['cohen_kappa']:.4f}")
    
    # Classification Report
    st.subheader("Reporte de Clasificación")
    
    report_df = evaluation.get_classification_report_df(metrics['classification_report'], class_names)
    st.dataframe(report_df, use_container_width=True)
    
    # Matriz de Confusión
    st.subheader("Matriz de Confusión")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_cm = visualization.plot_confusion_matrix(
            metrics['confusion_matrix'],
            class_names,
            normalize=False,
            title='Matriz de Confusión (Valores Absolutos)'
        )
        st.pyplot(fig_cm)
        plt.close()
    
    with col2:
        fig_cm_norm = visualization.plot_confusion_matrix(
            metrics['confusion_matrix'],
            class_names,
            normalize=True,
            title='Matriz de Confusión (Normalizada)'
        )
        st.pyplot(fig_cm_norm)
        plt.close()
    
    # Curvas ROC
    st.subheader("Curvas ROC")
    
    roc_data = evaluation.calculate_roc_curves_multiclass(
        processed_data['y_test'],
        metrics['y_pred_proba'],
        class_names
    )
    
    fig_roc = visualization.plot_roc_curves(roc_data, f'Curvas ROC - {model_name}')
    st.pyplot(fig_roc)
    plt.close()
    
    # Tabla de AUC por clase
    st.write("**AUC por Clase:**")
    auc_df = pd.DataFrame({
        'Clase': class_names,
        'AUC': [roc_data['auc'][i] for i in range(len(class_names))]
    })
    st.dataframe(auc_df, use_container_width=True)
    
    # Métricas por clase
    st.subheader("Métricas Detalladas por Clase")
    
    metrics_per_class = evaluation.calculate_metrics_per_class(
        processed_data['y_test'],
        metrics['y_pred'],
        class_names
    )
    
    st.dataframe(metrics_per_class, use_container_width=True)
    
    # Feature Importance (si aplica)
    if model_name == 'random_forest':
        st.subheader("Importancia de Características")
        
        feature_names = processed_data['feature_names']
        importance_df = models_module.get_feature_importance(model, feature_names, 'random_forest')
        
        if importance_df is not None:
            fig_imp = visualization.plot_feature_importance(importance_df, top_n=20)
            st.pyplot(fig_imp)
            plt.close()
            
            with st.expander("Ver tabla completa de importancias"):
                st.dataframe(importance_df, use_container_width=True)

def show_model_comparison(trained_models, processed_data, class_names):
    """Muestra comparación entre modelos."""
    st.header("Comparación de Modelos")
    
    # Evaluar todos los modelos
    all_metrics = {}
    
    for model_name, model_data in trained_models.items():
        model = model_data['model']
        model_type = 'keras' if model_name == 'dnn' else 'sklearn'
        
        metrics = evaluation.evaluate_model(
            model,
            processed_data['X_test'],
            processed_data['y_test'],
            model_type=model_type,
            class_names=class_names
        )
        
        all_metrics[model_name] = metrics
    
    # Tabla comparativa
    st.subheader("Tabla Comparativa de Métricas")
    
    comparison_df = evaluation.compare_models(all_metrics, metric='accuracy')
    st.dataframe(comparison_df, use_container_width=True)
    
    # Gráfico comparativo
    st.subheader("Comparación Visual")
    
    fig_comp = visualization.plot_model_comparison(comparison_df)
    st.pyplot(fig_comp)
    plt.close()
    
    # Mejor modelo por métrica
    st.subheader("Mejor Modelo por Métrica")
    
    metrics_to_check = ['accuracy', 'f1_weighted', 'auc_roc']
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if 'accuracy' in comparison_df.columns:
            best_acc = comparison_df.loc[comparison_df['accuracy'].idxmax(), 'Model']
            best_acc_val = comparison_df['accuracy'].max()
            st.metric("Mejor Accuracy", best_acc, f"{best_acc_val:.4f}")
    
    with col2:
        if 'f1_weighted' in comparison_df.columns:
            best_f1 = comparison_df.loc[comparison_df['f1_weighted'].idxmax(), 'Model']
            best_f1_val = comparison_df['f1_weighted'].max()
            st.metric("Mejor F1-Score", best_f1, f"{best_f1_val:.4f}")
    
    with col3:
        if 'auc_roc' in comparison_df.columns:
            valid_auc = comparison_df.dropna(subset=['auc_roc'])
            if len(valid_auc) > 0:
                best_auc = valid_auc.loc[valid_auc['auc_roc'].idxmax(), 'Model']
                best_auc_val = valid_auc['auc_roc'].max()
                st.metric("Mejor AUC-ROC", best_auc, f"{best_auc_val:.4f}")
    
    # Recomendación
    st.subheader("Recomendación")
    
    if 'accuracy' in comparison_df.columns:
        best_overall = comparison_df.loc[comparison_df['accuracy'].idxmax(), 'Model']
        st.success(f"**Modelo recomendado (basado en Accuracy):** {best_overall}")
        
        st.info("""
        **Consideraciones:**
        - Para diagnóstico médico, considerar balance entre Precision y Recall
        - Random Forest ofrece interpretabilidad via feature importance
        - DNN puede capturar relaciones no lineales complejas
        - SVM es robusto pero puede ser más lento en producción
        """)

def show_traditional_comparison(processed_data, class_names):
    """Muestra comparación con método tradicional."""
    st.header("Comparación con Método Tradicional")
    
    # Verificar si tenemos la variable de comparación
    if 'data' not in st.session_state:
        st.warning("Datos originales no disponibles")
        return
    
    df_original = st.session_state.data
    
    if config.COMPARISON_VAR not in df_original.columns:
        st.warning(f"Variable de comparación '{config.COMPARISON_VAR}' no disponible")
        return
    
    st.write(f"""
    Comparamos el rendimiento de los modelos ML con la interpretación tradicional 
    del laboratorio (variable '{config.COMPARISON_VAR}').
    """)
    
    # Preparar datos para comparación
    # Necesitamos mapear las interpretaciones tradicionales a diagnósticos
    
    st.info("""
    Nota: La interpretación tradicional usa categorías 'Negativo', 'Indeterminado', 'Positivo',
    mientras que el diagnóstico final especifica la enfermedad. Esta comparación es aproximada.
    """)
    
    # Mostrar distribución de interpretación tradicional
    st.subheader("Distribución de Interpretación Tradicional")
    
    trad_dist = df_original[config.COMPARISON_VAR].value_counts()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.bar(trad_dist.index, trad_dist.values, color=config.COLOR_PALETTE['primary'])
    ax.set_ylabel('Frecuencia')
    ax.set_title('Distribución de Interpretación Tradicional')
    
    for i, v in enumerate(trad_dist.values):
        ax.text(i, v, f'{v:,}', ha='center', va='bottom')
    
    st.pyplot(fig)
    plt.close()
    
    st.write("""
    Para una comparación completa, se necesitaría un mapeo entre las interpretaciones tradicionales
    y los diagnósticos específicos, lo cual depende de los protocolos del laboratorio.
    """)

def show_error_analysis(trained_models, processed_data, class_names):
    """Muestra análisis de errores."""
    st.header("Análisis de Errores")
    
    # Seleccionar modelo
    model_name = st.selectbox(
        "Seleccionar modelo para análisis de errores",
        list(trained_models.keys()),
        key='error_model'
    )
    
    model_data = trained_models[model_name]
    model = model_data['model']
    model_type = 'keras' if model_name == 'dnn' else 'sklearn'
    
    # Evaluar
    metrics = evaluation.evaluate_model(
        model,
        processed_data['X_test'],
        processed_data['y_test'],
        model_type=model_type,
        class_names=class_names
    )
    
    # Muestras mal clasificadas
    st.subheader("Muestras Mal Clasificadas")
    
    misclassified_df = evaluation.get_misclassified_samples(
        processed_data['X_test'],
        processed_data['y_test'],
        metrics['y_pred'],
        metrics['y_pred_proba'],
        n_samples=50
    )
    
    if len(misclassified_df) > 0:
        st.write(f"**Total de errores:** {len(misclassified_df)} de {len(processed_data['y_test'])} "
                f"({len(misclassified_df)/len(processed_data['y_test'])*100:.2f}%)")
        
        # Mapear clases a nombres
        if processed_data['label_encoder_target'] is not None:
            le = processed_data['label_encoder_target']
            misclassified_df['True_Class'] = le.inverse_transform(misclassified_df['True_Class'])
            misclassified_df['Predicted_Class'] = le.inverse_transform(misclassified_df['Predicted_Class'])
        
        st.dataframe(misclassified_df.head(50), use_container_width=True)
        
        # Distribución de errores por clase
        st.subheader("Distribución de Errores por Clase")
        
        error_dist = misclassified_df['True_Class'].value_counts()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(range(len(error_dist)), error_dist.values, 
              color=config.COLOR_PALETTE['error'])
        ax.set_xticks(range(len(error_dist)))
        ax.set_xticklabels(error_dist.index, rotation=45, ha='right')
        ax.set_ylabel('Número de Errores')
        ax.set_title('Errores por Clase Verdadera')
        
        st.pyplot(fig)
        plt.close()
    else:
        st.success("No hay errores de clasificación (100% de accuracy)")
    
    # Predicciones inciertas
    st.subheader("Predicciones con Mayor Incertidumbre")
    
    uncertain_df = evaluation.get_uncertain_predictions(
        metrics['y_pred_proba'],
        threshold=0.6,
        n_samples=50
    )
    
    if len(uncertain_df) > 0:
        st.write(f"""
        Predicciones con probabilidad máxima menor a 60%. 
        Total: {len(uncertain_df)} casos
        """)
        
        # Mapear clases
        if processed_data['label_encoder_target'] is not None:
            le = processed_data['label_encoder_target']
            uncertain_df['Predicted_Class'] = le.inverse_transform(uncertain_df['Predicted_Class'])
        
        st.dataframe(uncertain_df, use_container_width=True)
        
        # Histograma de probabilidades
        st.subheader("Distribución de Confianza en Predicciones")
        
        max_probas = np.max(metrics['y_pred_proba'], axis=1)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(max_probas, bins=50, color=config.COLOR_PALETTE['primary'], 
               edgecolor='black', alpha=0.7)
        ax.axvline(0.6, color='red', linestyle='--', linewidth=2, label='Umbral 60%')
        ax.set_xlabel('Probabilidad Máxima')
        ax.set_ylabel('Frecuencia')
        ax.set_title('Distribución de Confianza en Predicciones')
        ax.legend()
        
        st.pyplot(fig)
        plt.close()
    else:
        st.success("Todas las predicciones tienen alta confianza (>60%)")
