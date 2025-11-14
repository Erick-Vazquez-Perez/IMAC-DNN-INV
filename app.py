"""
Aplicación Streamlit para Análisis de ML en Diagnóstico de Enfermedades Autoinmunes.

Sistema de Machine Learning para evaluar la confiabilidad de modelos (Random Forest, 
SVM y Deep Neural Networks) en la mejora de la interpretación de resultados clínicos 
de enfermedades autoinmunes en laboratorios clínicos privados de CDMX.
"""
import streamlit as st
import sys
from pathlib import Path

# Agregar directorio de páginas al path
pages_dir = Path(__file__).parent / 'pages'
sys.path.insert(0, str(pages_dir))

import config
import utils

# Importar páginas
from pages import eda_page, training_page, evaluation_page, prediction_page

# Configuración de la página
st.set_page_config(
    page_title="ML para Diagnóstico de Enfermedades Autoinmunes",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        padding-bottom: 2rem;
    }
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: #f0f2f6;
        color: #555;
        text-align: center;
        padding: 10px 0;
        font-size: 0.9rem;
    }
    .stButton>button {
        width: 100%;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def init_session_state():
    """Inicializa el estado de la sesión."""
    if 'data' not in st.session_state:
        st.session_state.data = None
    
    if 'processed_data' not in st.session_state:
        st.session_state.processed_data = None
    
    if 'trained_models' not in st.session_state:
        st.session_state.trained_models = {}
    
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "Inicio"

def show_sidebar():
    """Muestra el sidebar con navegación."""
    with st.sidebar:
        # Logo y título
        st.markdown(f"""
        <div style='text-align: center; padding: 1rem 0;'>
            <h1 style='color: {config.COLOR_PALETTE["primary"]}; font-size: 1.5rem;'>
                Sistema ML para Diagnóstico
            </h1>
            <p style='color: #555; font-size: 0.9rem;'>
                Enfermedades Autoinmunes
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Información del proyecto
        with st.expander("Información del Proyecto"):
            st.write(f"""
            **{config.PROJECT_INFO['title']}**
            
            {config.PROJECT_INFO['subtitle']}
            
            **Institución:** {config.PROJECT_INFO['institution']}
            
            **Versión:** {config.PROJECT_INFO['version']}
            
            **Objetivo:**
            Evaluar la confiabilidad de sistemas de ML (Random Forest, SVM y DNN) 
            en la mejora de interpretación de resultados clínicos de enfermedades 
            autoinmunes comparando con métodos tradicionales.
            
            **Enfermedades evaluadas:**
            - Lupus Eritematoso Sistémico (LES)
            - Artritis Reumatoide (AR)
            - Síndrome de Sjögren
            - Tiroiditis de Hashimoto
            """)
        
        st.markdown("---")
        
        # Navegación
        st.subheader("Navegación")
        
        pages = {
            "Inicio": "Inicio",
            "Análisis Exploratorio": "EDA",
            "Entrenamiento": "Training",
            "Evaluación": "Evaluation",
            "Predicción": "Prediction"
        }
        
        selected_page = st.radio(
            "Selecciona una página",
            list(pages.keys()),
            key='navigation'
        )
        
        st.session_state.current_page = pages[selected_page]
        
        st.markdown("---")
        
        # Estado del sistema
        st.subheader("Estado del Sistema")
        
        if st.session_state.data is not None:
            st.success(f"✓ Datos cargados ({len(st.session_state.data):,} registros)")
        else:
            st.warning("○ Sin datos")
        
        if st.session_state.processed_data is not None:
            st.success("✓ Datos preprocesados")
        else:
            st.info("○ Datos no preprocesados")
        
        if len(st.session_state.trained_models) > 0:
            st.success(f"✓ {len(st.session_state.trained_models)} modelo(s) entrenado(s)")
            for model_name in st.session_state.trained_models.keys():
                st.write(f"  - {model_name}")
        else:
            st.info("○ Sin modelos entrenados")
        
        st.markdown("---")
        
        # Información adicional
        with st.expander("Acerca de"):
            st.write("""
            **Dataset:**
            - 50,000 registros
            - 58 variables
            - 40 biomarcadores clínicos
            - 10 variables técnicas
            - 5 variables diagnósticas
            
            **Modelos implementados:**
            - Random Forest
            - Support Vector Machine (SVM)
            - Deep Neural Network (DNN)
            
            **Métricas de evaluación:**
            - Accuracy, Precision, Recall, F1-Score
            - AUC-ROC multiclase
            - Matriz de confusión
            - Cohen's Kappa
            """)

def show_home_page():
    """Muestra la página de inicio."""
    st.markdown(f"""
    <div class='main-header'>
        {config.PROJECT_INFO['title']}
    </div>
    <div class='sub-header'>
        {config.PROJECT_INFO['subtitle']}
    </div>
    """, unsafe_allow_html=True)
    
    # Descripción del proyecto
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Descripción del Proyecto")
        
        st.write("""
        Esta aplicación implementa un sistema completo de Machine Learning para evaluar 
        la confiabilidad de diferentes modelos en el diagnóstico de enfermedades autoinmunes, 
        específicamente:
        
        - **Lupus Eritematoso Sistémico (LES)**
        - **Artritis Reumatoide (AR)**
        - **Síndrome de Sjögren**
        - **Tiroiditis de Hashimoto**
        
        El sistema compara el rendimiento de modelos de ML (Random Forest, SVM y Deep Neural Networks) 
        con los métodos tradicionales de interpretación utilizados en laboratorios clínicos 
        privados de la Ciudad de México.
        """)
        
        st.subheader("Características Principales")
        
        st.write("""
        1. **Análisis Exploratorio de Datos (EDA)**
           - Análisis de calidad de datos
           - Visualización de distribuciones
           - Correlaciones entre biomarcadores
           - Análisis temporal y geográfico
        
        2. **Preprocesamiento Avanzado**
           - Manejo de valores faltantes (imputación MICE)
           - Detección y tratamiento de outliers
           - Normalización y estandarización
           - Balanceo de clases (SMOTE)
        
        3. **Entrenamiento de Modelos**
           - Random Forest con feature importance
           - SVM con múltiples kernels
           - Deep Neural Networks configurables
           - Validación cruzada
        
        4. **Evaluación Exhaustiva**
           - Métricas completas por clase
           - Curvas ROC multiclase
           - Matrices de confusión
           - Análisis de errores
           - Comparación con método tradicional
        
        5. **Predicción en Tiempo Real**
           - Predicciones individuales
           - Predicción por lote
           - Interpretación de resultados
        """)
    
    with col2:
        st.header("Guía de Uso")
        
        st.info("""
        **Paso 1: Cargar Datos**
        
        Ve a "Análisis Exploratorio" y carga tu dataset en formato CSV o Excel.
        """)
        
        st.info("""
        **Paso 2: Explorar Datos**
        
        Analiza la calidad, distribuciones y correlaciones de tus datos.
        """)
        
        st.info("""
        **Paso 3: Entrenar Modelos**
        
        Configura el preprocesamiento y los hiperparámetros, luego entrena los modelos.
        """)
        
        st.info("""
        **Paso 4: Evaluar Resultados**
        
        Analiza las métricas, compara modelos y revisa los errores.
        """)
        
        st.info("""
        **Paso 5: Realizar Predicciones**
        
        Usa los modelos entrenados para hacer predicciones nuevas.
        """)
        
        st.markdown("---")
        
        st.header("Especificaciones Técnicas")
        
        st.write("""
        **Dataset esperado:**
        - Formato: CSV o Excel
        - Registros: ~50,000
        - Variables: 58 total
          - 3 demográficas
          - 40 biomarcadores
          - 10 técnicas
          - 5 diagnósticas
        
        **Requisitos:**
        - Python 3.8+
        - Streamlit
        - scikit-learn
        - TensorFlow/Keras
        - pandas, numpy
        - matplotlib, seaborn, plotly
        """)
    
    st.markdown("---")
    
    # Aviso importante
    st.warning("""
    **Aviso Importante:** Esta aplicación es una herramienta de investigación y apoyo al diagnóstico. 
    Los resultados deben ser interpretados por personal médico calificado. No sustituye el juicio 
    clínico profesional ni el análisis de laboratorio convencional.
    """)
    
    # Estadísticas rápidas si hay datos cargados
    if st.session_state.data is not None:
        st.markdown("---")
        st.header("Resumen de Datos Cargados")
        
        df = st.session_state.data
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Registros", f"{len(df):,}")
        with col2:
            st.metric("Total Variables", len(df.columns))
        with col3:
            if config.TARGET_VAR in df.columns:
                st.metric("Clases Únicas", df[config.TARGET_VAR].nunique())
        with col4:
            st.metric("Completitud", f"{(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}%")

def main():
    """Función principal de la aplicación."""
    # Inicializar estado
    init_session_state()
    
    # Crear directorios necesarios
    utils.create_directories()
    
    # Mostrar sidebar
    show_sidebar()
    
    # Mostrar página seleccionada
    current_page = st.session_state.current_page
    
    if current_page == "Inicio":
        show_home_page()
    
    elif current_page == "EDA":
        eda_page.show_eda_page()
    
    elif current_page == "Training":
        training_page.show_training_page()
    
    elif current_page == "Evaluation":
        evaluation_page.show_evaluation_page()
    
    elif current_page == "Prediction":
        prediction_page.show_prediction_page()
    
    # Footer
    st.markdown("""
    <div class='footer'>
        Sistema ML para Diagnóstico de Enfermedades Autoinmunes | 
        Investigación Clínica - Laboratorios CDMX | 
        © 2024
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
