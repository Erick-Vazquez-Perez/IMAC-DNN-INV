"""
Página de Análisis Exploratorio de Datos (EDA).
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import config
import data_loader
import visualization
import utils

def show_eda_page():
    """Muestra la página de EDA."""
    st.title("Análisis Exploratorio de Datos")
    st.write("Análisis exhaustivo del dataset de enfermedades autoinmunes")
    
    # Verificar si hay datos cargados
    if 'data' not in st.session_state or st.session_state.data is None:
        st.warning("Por favor, carga un dataset primero")
        
        # Opción para cargar datos aquí
        st.subheader("Cargar Dataset")
        uploaded_file = st.file_uploader("Selecciona archivo CSV o Excel", type=['csv', 'xlsx', 'xls'])
        
        if uploaded_file is not None:
            with st.spinner("Cargando datos..."):
                df = data_loader.load_data(uploaded_file)
                
                if df is not None:
                    st.session_state.data = df
                    st.success(f"Datos cargados exitosamente: {len(df)} registros")
                    st.rerun()
        return
    
    df = st.session_state.data
    
    # Tabs para organizar el contenido
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "Información General",
        "Calidad de Datos",
        "Variables Demográficas",
        "Variable Objetivo",
        "Biomarcadores",
        "Análisis Temporal",
        "Variables Técnicas",
        "Análisis Multivariado"
    ])
    
    # TAB 1: Información General
    with tab1:
        show_general_info(df)
    
    # TAB 2: Calidad de Datos
    with tab2:
        show_data_quality(df)
    
    # TAB 3: Variables Demográficas
    with tab3:
        show_demographic_analysis(df)
    
    # TAB 4: Variable Objetivo
    with tab4:
        show_target_analysis(df)
    
    # TAB 5: Biomarcadores
    with tab5:
        show_biomarker_analysis(df)
    
    # TAB 6: Análisis Temporal
    with tab6:
        show_temporal_analysis(df)
    
    # TAB 7: Variables Técnicas
    with tab7:
        show_technical_analysis(df)
    
    # TAB 8: Análisis Multivariado
    with tab8:
        show_multivariate_analysis(df)

def show_general_info(df):
    """Muestra información general del dataset."""
    st.header("Información General del Dataset")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Filas", f"{len(df):,}")
    with col2:
        st.metric("Columnas", len(df.columns))
    with col3:
        st.metric("Memoria", utils.calculate_memory_usage(df))
    with col4:
        st.metric("Duplicados", df.duplicated().sum())
    
    st.subheader("Dimensiones por Tipo de Variable")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Numéricas", len(df.select_dtypes(include=[np.number]).columns))
    with col2:
        st.metric("Categóricas", len(df.select_dtypes(include=['object', 'category']).columns))
    with col3:
        st.metric("Fechas", len(df.select_dtypes(include=['datetime64']).columns))
    
    st.subheader("Resumen Estadístico")
    st.dataframe(df.describe(), use_container_width=True)
    
    st.subheader("Tipos de Datos")
    dtype_df = pd.DataFrame({
        'Columna': df.columns,
        'Tipo': df.dtypes.values,
        'Valores Únicos': [df[col].nunique() for col in df.columns],
        'Valores Nulos': [df[col].isnull().sum() for col in df.columns]
    })
    st.dataframe(dtype_df, use_container_width=True)

def show_data_quality(df):
    """Muestra análisis de calidad de datos."""
    st.header("Análisis de Calidad de Datos")
    
    # Valores faltantes
    st.subheader("Valores Faltantes")
    missing_df = data_loader.get_missing_values_summary(df)
    
    if len(missing_df) > 0:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig = visualization.plot_missing_values(missing_df)
            st.pyplot(fig)
            plt.close()
        
        with col2:
            st.dataframe(missing_df, use_container_width=True)
            st.metric("Total Variables con Faltantes", len(missing_df))
            st.metric("Completitud Promedio", 
                     f"{100 - missing_df['Missing_Percentage'].mean():.2f}%")
    else:
        st.success("No hay valores faltantes en el dataset")
    
    # Outliers
    st.subheader("Detección de Outliers")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) > 0:
        outlier_method = st.selectbox("Método de detección", ['IQR', 'Z-Score'])
        
        if outlier_method == 'IQR':
            outliers_df = data_loader.detect_outliers_in_dataset(df, numeric_cols, method='iqr', threshold=1.5)
        else:
            outliers_df = data_loader.detect_outliers_in_dataset(df, numeric_cols, method='zscore', threshold=3)
        
        # Mostrar top 20 variables con más outliers
        outliers_display = outliers_df.sort_values('Outliers', ascending=False).head(20)
        st.dataframe(outliers_display, use_container_width=True)
        
        st.metric("Total de Variables con Outliers", 
                 len(outliers_df[outliers_df['Outliers'] > 0]))
    
    # Resumen de calidad
    st.subheader("Resumen de Calidad por Variable")
    quality_df = data_loader.get_data_quality_summary(df)
    st.dataframe(quality_df, use_container_width=True, height=400)

def show_demographic_analysis(df):
    """Muestra análisis de variables demográficas."""
    st.header("Análisis de Variables Demográficas")
    
    # Edad
    if 'age' in df.columns:
        st.subheader("Distribución de Edad")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig = visualization.plot_age_distribution(df, 'age')
            st.pyplot(fig)
            plt.close()
        
        with col2:
            st.write("**Estadísticas**")
            st.metric("Media", f"{df['age'].mean():.1f} años")
            st.metric("Mediana", f"{df['age'].median():.1f} años")
            st.metric("Desv. Est.", f"{df['age'].std():.1f}")
            st.metric("Rango", f"{df['age'].min():.0f} - {df['age'].max():.0f}")
    
    # Sexo
    if 'ptnt_sex' in df.columns:
        st.subheader("Distribución por Sexo")
        
        sex_dist = df['ptnt_sex'].value_counts()
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.bar(sex_dist.index, sex_dist.values, color=[config.COLOR_PALETTE['primary'], config.COLOR_PALETTE['secondary']])
            ax.set_ylabel('Frecuencia')
            ax.set_title('Distribución por Sexo')
            for i, v in enumerate(sex_dist.values):
                ax.text(i, v, f'{v:,}\n({v/len(df)*100:.1f}%)', ha='center', va='bottom')
            st.pyplot(fig)
            plt.close()
        
        with col2:
            st.write("**Frecuencias**")
            for sex, count in sex_dist.items():
                st.metric(sex, f"{count:,} ({count/len(df)*100:.1f}%)")
    
    # Ubicación (alcaldías)
    if 'eqp_location' in df.columns:
        st.subheader("Distribución por Alcaldía (CDMX)")
        
        location_dist = df['eqp_location'].value_counts().head(16)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(range(len(location_dist)), location_dist.values, color=config.COLOR_PALETTE['info'])
        ax.set_yticks(range(len(location_dist)))
        ax.set_yticklabels(location_dist.index)
        ax.set_xlabel('Número de Casos')
        ax.set_title('Top 16 Alcaldías por Número de Casos')
        ax.invert_yaxis()
        
        for i, v in enumerate(location_dist.values):
            ax.text(v, i, f' {v:,}', va='center')
        
        st.pyplot(fig)
        plt.close()

def show_target_analysis(df):
    """Muestra análisis de variable objetivo."""
    st.header("Análisis de Variable Objetivo")
    
    if config.TARGET_VAR not in df.columns:
        st.error(f"Variable objetivo '{config.TARGET_VAR}' no encontrada")
        return
    
    # Distribución de clases
    distribution = data_loader.get_class_distribution(df, config.TARGET_VAR)
    
    st.subheader("Distribución de Diagnósticos")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_bar, fig_pie = visualization.plot_class_distribution(distribution, config.TARGET_VAR)
        st.pyplot(fig_bar)
        plt.close()
    
    with col2:
        st.pyplot(fig_pie)
        plt.close()
    
    # Tabla de frecuencias
    st.subheader("Tabla de Frecuencias")
    st.dataframe(distribution, use_container_width=True)
    
    # Verificar balance
    is_imbalanced, ratio, minority_class = data_loader.check_class_imbalance(df, config.TARGET_VAR, threshold=0.3)
    
    st.subheader("Balance de Clases")
    
    if is_imbalanced:
        st.warning(f"El dataset presenta desbalance de clases. Clase minoritaria: {minority_class} (ratio: {ratio:.3f})")
        st.info("Recomendación: Considerar técnicas de balanceo como SMOTE o ponderación de clases durante el entrenamiento.")
    else:
        st.success(f"El dataset está relativamente balanceado (ratio: {ratio:.3f})")

def show_biomarker_analysis(df):
    """Muestra análisis de biomarcadores."""
    st.header("Análisis de Biomarcadores")
    
    # Seleccionar biomarcadores disponibles
    available_biomarkers = [b for b in config.KEY_BIOMARKERS if b in df.columns]
    
    if len(available_biomarkers) == 0:
        st.warning("No se encontraron biomarcadores en el dataset")
        return
    
    # Estadísticas descriptivas
    st.subheader("Estadísticas Descriptivas (Top 10 Biomarcadores)")
    biomarker_stats = df[available_biomarkers[:10]].describe()
    st.dataframe(biomarker_stats, use_container_width=True)
    
    # Boxplots por diagnóstico
    if config.TARGET_VAR in df.columns:
        st.subheader("Distribución de Biomarcadores por Diagnóstico")
        
        selected_biomarker = st.selectbox("Seleccionar biomarcador", available_biomarkers)
        
        if selected_biomarker:
            class_names = df[config.TARGET_VAR].unique().tolist()
            figures = visualization.plot_boxplots_by_class(df, [selected_biomarker], 
                                                          config.TARGET_VAR, class_names)
            
            if len(figures) > 0:
                _, fig = figures[0]
                st.pyplot(fig)
                plt.close()
    
    # Matriz de correlación
    st.subheader("Matriz de Correlación de Biomarcadores")
    
    corr_matrix = data_loader.get_correlation_matrix(df, available_biomarkers[:20], method='pearson')
    
    fig = visualization.plot_correlation_matrix(corr_matrix, 'Correlación entre Biomarcadores Principales')
    st.pyplot(fig)
    plt.close()
    
    # Correlaciones altas
    high_corr = data_loader.find_high_correlations(corr_matrix, threshold=0.8)
    
    if len(high_corr) > 0:
        st.subheader("Variables con Alta Correlación (>0.8)")
        st.dataframe(high_corr, use_container_width=True)
    else:
        st.success("No se encontraron correlaciones excesivamente altas entre biomarcadores")

def show_temporal_analysis(df):
    """Muestra análisis temporal."""
    st.header("Análisis Temporal")
    
    date_cols = ['processing_date', 'diag_date']
    available_date_col = None
    
    for col in date_cols:
        if col in df.columns:
            available_date_col = col
            break
    
    if available_date_col is None:
        st.warning("No se encontraron columnas de fecha en el dataset")
        return
    
    st.subheader("Distribución de Casos en el Tiempo")
    
    fig = visualization.plot_temporal_distribution(df, available_date_col)
    st.pyplot(fig)
    plt.close()
    
    # Estadísticas temporales
    df_temp = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df_temp[available_date_col]):
        df_temp[available_date_col] = pd.to_datetime(df_temp[available_date_col], errors='coerce')
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Fecha Mínima", df_temp[available_date_col].min().strftime('%Y-%m-%d'))
    with col2:
        st.metric("Fecha Máxima", df_temp[available_date_col].max().strftime('%Y-%m-%d'))
    with col3:
        date_range = (df_temp[available_date_col].max() - df_temp[available_date_col].min()).days
        st.metric("Rango (días)", f"{date_range:,}")

def show_technical_analysis(df):
    """Muestra análisis de variables técnicas."""
    st.header("Análisis de Variables Técnicas")
    
    # Equipos
    if 'il_equip' in df.columns:
        st.subheader("Distribución por Equipo")
        
        equip_dist = df['il_equip'].value_counts().head(10)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(range(len(equip_dist)), equip_dist.values, color=config.COLOR_PALETTE['secondary'])
        ax.set_xticks(range(len(equip_dist)))
        ax.set_xticklabels(equip_dist.index, rotation=45, ha='right')
        ax.set_ylabel('Número de Muestras')
        ax.set_title('Top 10 Equipos por Volumen')
        st.pyplot(fig)
        plt.close()
    
    # Laboratorios
    if 'laboratory_id' in df.columns:
        st.subheader("Distribución por Laboratorio")
        
        lab_dist = df['laboratory_id'].value_counts().head(20)
        st.bar_chart(lab_dist)
    
    # Control de calidad
    if 'qa_ctrl_il' in df.columns:
        st.subheader("Control de Calidad Interno")
        
        qa_dist = df['qa_ctrl_il'].value_counts()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Distribución**")
            st.dataframe(qa_dist.reset_index().rename(columns={'index': 'Estado', 'qa_ctrl_il': 'Frecuencia'}))
        
        with col2:
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.pie(qa_dist.values, labels=qa_dist.index, autopct='%1.1f%%', startangle=90)
            ax.set_title('Control de Calidad Interno')
            st.pyplot(fig)
            plt.close()

def show_multivariate_analysis(df):
    """Muestra análisis multivariado."""
    st.header("Análisis Multivariado")
    
    # PCA
    st.subheader("Análisis de Componentes Principales (PCA)")
    
    if config.TARGET_VAR not in df.columns:
        st.warning("Variable objetivo no disponible para PCA coloreado")
        return
    
    # Seleccionar biomarcadores numéricos
    numeric_biomarkers = [b for b in config.BIOMARKERS if b in df.columns 
                         and pd.api.types.is_numeric_dtype(df[b])]
    
    if len(numeric_biomarkers) < 2:
        st.warning("Se necesitan al menos 2 biomarcadores numéricos para PCA")
        return
    
    with st.spinner("Calculando PCA..."):
        # Preparar datos
        df_pca = df[numeric_biomarkers + [config.TARGET_VAR]].dropna()
        
        X = df_pca[numeric_biomarkers]
        y = df_pca[config.TARGET_VAR]
        
        # Escalar
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        # Crear DataFrame para visualización
        pca_df = pd.DataFrame({
            'PC1': X_pca[:, 0],
            'PC2': X_pca[:, 1],
            config.TARGET_VAR: y
        })
        
        # Gráfico interactivo
        fig = visualization.create_interactive_scatter_pca(pca_df, config.TARGET_VAR, 
                                                          config.TARGET_CLASSES)
        st.plotly_chart(fig, use_container_width=True)
        
        # Varianza explicada
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Varianza PC1", f"{pca.explained_variance_ratio_[0]*100:.2f}%")
        with col2:
            st.metric("Varianza PC2", f"{pca.explained_variance_ratio_[1]*100:.2f}%")
        with col3:
            st.metric("Varianza Total", f"{pca.explained_variance_ratio_.sum()*100:.2f}%")
    
    # Análisis de interpretación actual vs diagnóstico final
    if config.COMPARISON_VAR in df.columns:
        st.subheader("Concordancia: Interpretación Actual vs Diagnóstico Final")
        
        # Matriz de confusión entre interpretación y diagnóstico
        from sklearn.metrics import confusion_matrix, cohen_kappa_score
        
        df_clean = df[[config.COMPARISON_VAR, config.TARGET_VAR]].dropna()
        
        # Codificar para matriz
        from sklearn.preprocessing import LabelEncoder
        le_comp = LabelEncoder()
        le_target = LabelEncoder()
        
        y_comp_encoded = le_comp.fit_transform(df_clean[config.COMPARISON_VAR])
        y_target_encoded = le_target.fit_transform(df_clean[config.TARGET_VAR])
        
        cm = confusion_matrix(y_target_encoded, y_comp_encoded)
        
        fig = visualization.plot_confusion_matrix(
            cm, 
            le_target.classes_,
            normalize=True,
            title='Concordancia entre Interpretación Actual y Diagnóstico Final'
        )
        st.pyplot(fig)
        plt.close()
        
        # Kappa de Cohen
        kappa = cohen_kappa_score(y_target_encoded, y_comp_encoded)
        st.metric("Coeficiente Kappa de Cohen", f"{kappa:.3f}")
        
        if kappa < 0.4:
            st.warning("Concordancia pobre entre interpretación actual y diagnóstico final")
        elif kappa < 0.6:
            st.info("Concordancia moderada entre interpretación actual y diagnóstico final")
        elif kappa < 0.8:
            st.success("Concordancia buena entre interpretación actual y diagnóstico final")
        else:
            st.success("Concordancia excelente entre interpretación actual y diagnóstico final")
