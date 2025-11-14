"""
Página de Predicción en Tiempo Real.
"""
import streamlit as st
import pandas as pd
import numpy as np
import config

def show_prediction_page():
    """Muestra la página de predicción."""
    st.title("Predicción en Tiempo Real")
    st.write("Realiza predicciones de diagnóstico con modelos entrenados")
    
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
        class_names = config.TARGET_CLASSES
    
    # Tabs
    tab1, tab2 = st.tabs([
        "Predicción Individual",
        "Predicción por Lote"
    ])
    
    with tab1:
        show_individual_prediction(trained_models, processed_data, class_names)
    
    with tab2:
        show_batch_prediction(trained_models, processed_data, class_names)

def show_individual_prediction(trained_models, processed_data, class_names):
    """Muestra interfaz de predicción individual."""
    st.header("Predicción Individual")
    
    # Seleccionar modelo
    model_name = st.selectbox(
        "Seleccionar modelo para predicción",
        list(trained_models.keys())
    )
    
    st.subheader("Ingresar Valores de Biomarcadores")
    
    # Obtener features del dataset procesado
    feature_names = processed_data['feature_names']
    
    # Crear formulario con los biomarcadores principales
    available_biomarkers = [f for f in feature_names if f in config.KEY_BIOMARKERS]
    
    if len(available_biomarkers) == 0:
        st.warning("No hay biomarcadores disponibles para predicción")
        return
    
    st.write("Ingresa los valores de los biomarcadores principales:")
    
    input_data = {}
    
    # Crear columnas para organizar inputs
    col1, col2 = st.columns(2)
    
    for i, biomarker in enumerate(available_biomarkers[:10]):
        with col1 if i % 2 == 0 else col2:
            # Obtener rango de referencia si está disponible
            if biomarker in config.BIOMARKER_RANGES:
                range_info = config.BIOMARKER_RANGES[biomarker]
                min_val = range_info['min']
                max_val = range_info['max']
                
                value = st.number_input(
                    f"{biomarker}",
                    min_value=float(min_val),
                    max_value=float(max_val),
                    value=float(range_info.get('normal_max', (min_val + max_val) / 2)),
                    step=0.1,
                    help=f"Rango: {min_val}-{max_val} {range_info.get('unit', '')}"
                )
            else:
                # Si no hay rango, usar valores genéricos
                value = st.number_input(
                    f"{biomarker}",
                    value=0.0,
                    step=0.1
                )
            
            input_data[biomarker] = value
    
    # Agregar valores por defecto para otras features si es necesario
    for feature in feature_names:
        if feature not in input_data:
            # Usar mediana o valor por defecto
            if feature in processed_data['X_train'].columns:
                input_data[feature] = processed_data['X_train'][feature].median()
            else:
                input_data[feature] = 0.0
    
    # Botón de predicción
    if st.button("Realizar Predicción", type="primary"):
        with st.spinner("Realizando predicción..."):
            try:
                # Crear DataFrame con los valores de entrada
                input_df = pd.DataFrame([input_data])
                
                # Asegurar que tenga todas las columnas en el orden correcto
                input_df = input_df[feature_names]
                
                # Obtener modelo
                model = trained_models[model_name]['model']
                model_type = 'keras' if model_name == 'dnn' else 'sklearn'
                
                # Hacer predicción
                if model_type == 'keras':
                    y_pred_proba = model.predict(input_df, verbose=0)
                    y_pred = np.argmax(y_pred_proba, axis=1)
                else:
                    y_pred = model.predict(input_df)
                    y_pred_proba = model.predict_proba(input_df)
                
                # Mostrar resultados
                st.success("Predicción completada")
                
                st.subheader("Resultados de la Predicción")
                
                # Diagnóstico predicho
                predicted_class_idx = y_pred[0]
                predicted_class = class_names[predicted_class_idx]
                confidence = y_pred_proba[0][predicted_class_idx] * 100
                
                st.markdown(f"### Diagnóstico Predicho: **{predicted_class}**")
                st.markdown(f"### Confianza: **{confidence:.2f}%**")
                
                # Mostrar todas las probabilidades
                st.subheader("Probabilidades por Clase")
                
                prob_df = pd.DataFrame({
                    'Diagnóstico': class_names,
                    'Probabilidad': y_pred_proba[0] * 100
                }).sort_values('Probabilidad', ascending=False)
                
                # Gráfico de barras
                import matplotlib.pyplot as plt
                
                fig, ax = plt.subplots(figsize=(10, 6))
                
                colors = [config.DISEASE_COLORS.get(cls, config.COLOR_PALETTE['primary']) 
                         for cls in prob_df['Diagnóstico']]
                
                bars = ax.barh(range(len(prob_df)), prob_df['Probabilidad'], color=colors)
                ax.set_yticks(range(len(prob_df)))
                ax.set_yticklabels(prob_df['Diagnóstico'])
                ax.set_xlabel('Probabilidad (%)')
                ax.set_title('Probabilidades de Diagnóstico')
                ax.invert_yaxis()
                
                for i, v in enumerate(prob_df['Probabilidad']):
                    ax.text(v + 1, i, f'{v:.2f}%', va='center')
                
                st.pyplot(fig)
                plt.close()
                
                # Tabla
                st.dataframe(prob_df.reset_index(drop=True), use_container_width=True)
                
                # Interpretación
                st.subheader("Interpretación")
                
                if confidence >= 80:
                    st.success(f"Predicción de alta confianza. El modelo indica fuertemente {predicted_class}.")
                elif confidence >= 60:
                    st.info(f"Predicción de confianza moderada. Se recomienda confirmación adicional.")
                else:
                    st.warning(f"Predicción de baja confianza. Se recomienda evaluación clínica adicional.")
                
                # Biomarcadores relevantes
                if model_name == 'random_forest':
                    st.subheader("Biomarcadores Más Relevantes para esta Predicción")
                    st.write("""
                    Para Random Forest, los biomarcadores más importantes globalmente son:
                    """)
                    
                    import models as models_module
                    importance_df = models_module.get_feature_importance(
                        model, feature_names, 'random_forest'
                    )
                    
                    if importance_df is not None:
                        top_features = importance_df.head(5)
                        for idx, row in top_features.iterrows():
                            feature = row['Feature']
                            importance = row['Importance']
                            if feature in input_data:
                                st.write(f"- **{feature}**: {input_data[feature]:.2f} (importancia: {importance:.4f})")
                
            except Exception as e:
                st.error(f"Error en predicción: {str(e)}")
                st.exception(e)

def show_batch_prediction(trained_models, processed_data, class_names):
    """Muestra interfaz de predicción por lote."""
    st.header("Predicción por Lote")
    
    st.write("""
    Carga un archivo CSV o Excel con múltiples casos para realizar predicciones en lote.
    El archivo debe contener las mismas columnas que el dataset de entrenamiento.
    """)
    
    # Seleccionar modelo
    model_name = st.selectbox(
        "Seleccionar modelo para predicción por lote",
        list(trained_models.keys()),
        key='batch_model'
    )
    
    # Subir archivo
    uploaded_file = st.file_uploader("Cargar archivo con casos", type=['csv', 'xlsx', 'xls'])
    
    if uploaded_file is not None:
        try:
            # Cargar datos
            import data_loader
            df_new = data_loader.load_data(uploaded_file)
            
            if df_new is None:
                return
            
            st.success(f"Archivo cargado: {len(df_new)} registros")
            
            # Mostrar preview
            with st.expander("Vista previa de datos"):
                st.dataframe(df_new.head(10), use_container_width=True)
            
            # Botón de predicción
            if st.button("Realizar Predicciones en Lote", type="primary"):
                with st.spinner("Realizando predicciones..."):
                    try:
                        # Preparar datos usando el mismo preprocessor
                        preprocessor = processed_data['preprocessor']
                        feature_names = processed_data['feature_names']
                        
                        # Seleccionar features
                        X_new = df_new[feature_names].copy()
                        
                        # Aplicar preprocesamiento
                        X_new_processed = preprocessor.transform(X_new)
                        
                        # Obtener modelo
                        model = trained_models[model_name]['model']
                        model_type = 'keras' if model_name == 'dnn' else 'sklearn'
                        
                        # Hacer predicciones
                        if model_type == 'keras':
                            y_pred_proba = model.predict(X_new_processed, verbose=0)
                            y_pred = np.argmax(y_pred_proba, axis=1)
                        else:
                            y_pred = model.predict(X_new_processed)
                            y_pred_proba = model.predict_proba(X_new_processed)
                        
                        # Crear DataFrame de resultados
                        results_df = df_new.copy()
                        results_df['Predicted_Class_Index'] = y_pred
                        results_df['Predicted_Class'] = [class_names[i] for i in y_pred]
                        results_df['Confidence'] = [y_pred_proba[i][y_pred[i]] * 100 for i in range(len(y_pred))]
                        
                        # Agregar todas las probabilidades
                        for i, class_name in enumerate(class_names):
                            results_df[f'Prob_{class_name}'] = y_pred_proba[:, i] * 100
                        
                        # Mostrar resultados
                        st.success("Predicciones completadas")
                        
                        st.subheader("Resultados de Predicción")
                        
                        # Resumen
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Total Predicciones", len(results_df))
                        with col2:
                            st.metric("Confianza Promedio", f"{results_df['Confidence'].mean():.2f}%")
                        with col3:
                            high_conf = (results_df['Confidence'] >= 80).sum()
                            st.metric("Alta Confianza (>80%)", f"{high_conf} ({high_conf/len(results_df)*100:.1f}%)")
                        
                        # Distribución de predicciones
                        st.subheader("Distribución de Predicciones")
                        
                        pred_dist = results_df['Predicted_Class'].value_counts()
                        
                        import matplotlib.pyplot as plt
                        
                        fig, ax = plt.subplots(figsize=(10, 6))
                        
                        colors = [config.DISEASE_COLORS.get(cls, config.COLOR_PALETTE['primary']) 
                                 for cls in pred_dist.index]
                        
                        ax.bar(range(len(pred_dist)), pred_dist.values, color=colors)
                        ax.set_xticks(range(len(pred_dist)))
                        ax.set_xticklabels(pred_dist.index, rotation=45, ha='right')
                        ax.set_ylabel('Frecuencia')
                        ax.set_title('Distribución de Diagnósticos Predichos')
                        
                        for i, v in enumerate(pred_dist.values):
                            ax.text(i, v, f'{v}\n({v/len(results_df)*100:.1f}%)', 
                                   ha='center', va='bottom')
                        
                        st.pyplot(fig)
                        plt.close()
                        
                        # Tabla de resultados
                        st.subheader("Tabla de Resultados")
                        
                        # Seleccionar columnas principales para mostrar
                        display_cols = ['Predicted_Class', 'Confidence'] + \
                                      [f'Prob_{c}' for c in class_names]
                        
                        # Agregar algunas columnas originales si existen
                        for col in ['patient_id', 'age', 'ptnt_sex']:
                            if col in results_df.columns and col not in display_cols:
                                display_cols.insert(0, col)
                        
                        st.dataframe(results_df[display_cols], use_container_width=True, height=400)
                        
                        # Opción de descarga
                        st.subheader("Descargar Resultados")
                        
                        csv = results_df.to_csv(index=False).encode('utf-8')
                        
                        st.download_button(
                            label="Descargar resultados como CSV",
                            data=csv,
                            file_name=f"predicciones_{model_name}.csv",
                            mime="text/csv"
                        )
                        
                    except Exception as e:
                        st.error(f"Error en predicción por lote: {str(e)}")
                        st.exception(e)
        
        except Exception as e:
            st.error(f"Error cargando archivo: {str(e)}")
