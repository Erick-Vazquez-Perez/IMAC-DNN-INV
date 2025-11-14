# Sistema de Machine Learning para Diagnóstico de Enfermedades Autoinmunes

Aplicación Streamlit completa para análisis de Machine Learning en el diagnóstico de enfermedades autoinmunes en laboratorios clínicos privados de la Ciudad de México.

## Descripción del Proyecto

Esta aplicación implementa un sistema completo de evaluación de modelos de Machine Learning (Random Forest, Support Vector Machine y Deep Neural Networks) para mejorar la interpretación de resultados clínicos de enfermedades autoinmunes:

- **Lupus Eritematoso Sistémico (LES)**
- **Artritis Reumatoide (AR)**
- **Síndrome de Sjögren**
- **Tiroiditis de Hashimoto**

El objetivo es comparar el rendimiento de estos modelos con los métodos tradicionales de interpretación utilizados en laboratorios clínicos.

## Características Principales

### 1. Análisis Exploratorio de Datos (EDA)
- Información general del dataset
- Análisis de calidad de datos (valores faltantes, outliers)
- Análisis de variables demográficas
- Análisis de variable objetivo y balance de clases
- Análisis de biomarcadores (distribuciones, correlaciones)
- Análisis temporal
- Análisis de variables técnicas
- Análisis multivariado (PCA, concordancia)

### 2. Preprocesamiento y Entrenamiento
- Configuración de preprocesamiento:
  - Manejo de valores faltantes (mediana, media, MICE)
  - Manejo de outliers (mantener, eliminar, winsorizar)
  - Normalización (StandardScaler, MinMaxScaler, RobustScaler)
  - Balanceo de clases (SMOTE, Random Oversampling/Undersampling)
- División estratificada de datos (train/val/test)
- Configuración de hiperparámetros por modelo
- Entrenamiento con progress tracking
- Validación cruzada opcional

### 3. Evaluación y Resultados
- Métricas completas por modelo y por clase
- Matrices de confusión (absoluta y normalizada)
- Curvas ROC multiclase con AUC
- Comparación entre modelos
- Comparación con método tradicional
- Análisis de errores y predicciones inciertas
- Feature importance (Random Forest)

### 4. Predicción en Tiempo Real
- Predicción individual con interfaz de formulario
- Predicción por lote desde archivo
- Visualización de probabilidades
- Interpretación de resultados
- Descarga de resultados

## Estructura del Proyecto

```
IMAC DNN INV/
│
├── app.py                      # Aplicación principal Streamlit
├── config.py                   # Configuración centralizada
├── utils.py                    # Funciones auxiliares
├── data_loader.py              # Carga y validación de datos
├── preprocessing.py            # Preprocesamiento de datos
├── models.py                   # Definición y entrenamiento de modelos
├── evaluation.py               # Evaluación de modelos
├── visualization.py            # Funciones de visualización
├── requirements.txt            # Dependencias
├── README.md                   # Este archivo
│
├── pages/                      # Módulo de páginas
│   ├── __init__.py
│   ├── eda_page.py            # Página de EDA
│   ├── training_page.py       # Página de entrenamiento
│   ├── evaluation_page.py     # Página de evaluación
│   └── prediction_page.py     # Página de predicción
│
├── models/                     # Modelos entrenados (generado)
├── data/                       # Datasets procesados (generado)
├── results/                    # Resultados exportados (generado)
└── logs/                       # Logs de la aplicación (generado)
```

## Requisitos del Sistema

- Python 3.8 o superior
- 4GB RAM mínimo (8GB recomendado)
- Espacio en disco: ~500MB para dependencias

## Instalación

1. **Clonar o descargar el proyecto**

2. **Crear entorno virtual (recomendado)**
   ```bash
   python -m venv venv
   
   # Windows PowerShell
   .\venv\Scripts\Activate.ps1
   
   # Windows CMD
   .\venv\Scripts\activate.bat
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Instalar dependencias**
   ```bash
   pip install -r requirements.txt
   ```

## Uso

### Iniciar la aplicación

```bash
streamlit run app.py
```

La aplicación se abrirá automáticamente en tu navegador en `http://localhost:8501`

### Flujo de trabajo recomendado

1. **Cargar Datos**
   - Ve a "Análisis Exploratorio"
   - Carga tu dataset en formato CSV o Excel
   - El dataset debe contener las 58 variables especificadas

2. **Explorar Datos**
   - Revisa las diferentes pestañas de EDA
   - Identifica problemas de calidad
   - Analiza distribuciones y correlaciones

3. **Configurar Preprocesamiento**
   - Ve a "Entrenamiento"
   - Configura manejo de valores faltantes
   - Configura manejo de outliers
   - Selecciona método de normalización
   - Elige método de balanceo si es necesario
   - Ejecuta preprocesamiento

4. **Configurar y Entrenar Modelos**
   - Selecciona modelos a entrenar
   - Configura hiperparámetros (o usa valores por defecto)
   - Inicia entrenamiento
   - Revisa métricas de entrenamiento

5. **Evaluar Resultados**
   - Ve a "Evaluación"
   - Revisa métricas individuales por modelo
   - Compara modelos entre sí
   - Analiza errores y casos límite

6. **Realizar Predicciones**
   - Ve a "Predicción"
   - Ingresa valores manualmente o carga archivo
   - Obtén diagnóstico predicho con probabilidades
   - Descarga resultados

## Estructura del Dataset

### Variables Demográficas (3)
- `patient_id`: ID del paciente
- `age`: Edad
- `ptnt_sex`: Sexo

### Biomarcadores Clínicos (40)
- `ana_valor`, `anti_dsdna_valor`, `rf_valor`, `anti_ccp_valor`
- `anti_tpo_valor`, `anti_tiroglobulina_valor`, `anti_ssa_ro_valor`
- `anti_ssb_la_valor`, `anti_sm_valor`, `anti_rnp_valor`
- `anti_scl70_valor`, `anti_centromero_valor`, `anti_jo1_valor`
- `anca_c_valor`, `anca_p_valor`, `anti_pr3_valor`, `anti_mpo_valor`
- `complement_c3`, `complement_c4`, `vsg`, `pcr`
- `anti_cardiolipin_igg`, `anti_cardiolipin_igm`
- `anti_b2gp1_igg`, `anti_b2gp1_igm`
- `anticoagulant_lupus`, `anti_histonas_valor`
- `anti_nucleosome_valor`, `anti_chromatin_valor`
- `crioglobulines`, `creatinine`, `bun`, `albumine`, `globulines`
- `igg_total`, `iga_total`, `igm_total`
- `anti_peptide_citrulline`, `anti_mcv`, `patron_ifi_ana`

### Variables Técnicas (10)
- `il_equip`: Equipo utilizado
- `processing_date`: Fecha de procesamiento
- `processing_time`: Hora de procesamiento
- `rctv_lot`: Lote de reactivo
- `qa_ctrl_il`: Control de calidad interno
- `qa_ctrl_extrn`: Control de calidad externo
- `operator_id`: ID del operador
- `laboratory_id`: ID del laboratorio
- `sample_type`: Tipo de muestra
- `hris_processing`: Tiempo de procesamiento

### Variables Diagnósticas (5)
- `actual_intrp`: Interpretación actual (Negativo/Indeterminado/Positivo)
- `fnl_diag`: Diagnóstico final (LES/AR/Sjögren/Hashimoto/Negativo) **[VARIABLE OBJETIVO]**
- `diag_date`: Fecha de diagnóstico
- `diag_mthd`: Método de confirmación
- `eqp_location`: Ubicación (alcaldía CDMX)

## Modelos Implementados

### 1. Random Forest
- Clasificador de ensamble basado en árboles de decisión
- Proporciona feature importance
- Hiperparámetros configurables: n_estimators, max_depth, etc.

### 2. Support Vector Machine (SVM)
- Clasificador basado en máquinas de vectores de soporte
- Múltiples kernels disponibles (RBF, linear, poly)
- Parámetros C y gamma configurables

### 3. Deep Neural Network (DNN)
- Red neuronal profunda con TensorFlow/Keras
- Arquitectura configurable (capas y neuronas)
- Early stopping y reducción de learning rate
- Dropout para regularización

## Métricas de Evaluación

- **Accuracy**: Precisión general
- **Precision**: Precisión por clase
- **Recall**: Sensibilidad por clase
- **F1-Score**: Media armónica de precision y recall
- **AUC-ROC**: Área bajo la curva ROC (multiclase)
- **Cohen's Kappa**: Concordancia ajustada por azar
- **Matriz de Confusión**: Visualización de errores

## Notas Importantes

### Consideraciones Clínicas

Esta aplicación es una herramienta de investigación y apoyo al diagnóstico. Los resultados deben ser interpretados por personal médico calificado. **No sustituye el juicio clínico profesional** ni el análisis de laboratorio convencional.

### Rendimiento

Para datasets de 50,000 registros:
- EDA: ~10-30 segundos
- Preprocesamiento: ~30-60 segundos
- Random Forest: ~1-3 minutos
- SVM: ~5-15 minutos (dependiendo de kernel y parámetros)
- DNN: ~5-20 minutos (dependiendo de arquitectura y epochs)

### Optimización

La aplicación usa `st.cache_data` y `st.cache_resource` para optimizar el rendimiento. Los datos y modelos se mantienen en memoria durante la sesión.

## Solución de Problemas

### Error: "Variable objetivo no encontrada"
Asegúrate de que tu dataset contenga la columna `fnl_diag` con los diagnósticos.

### Error: "Faltan biomarcadores"
Verifica que tu dataset contenga al menos los biomarcadores principales listados en la documentación.

### Error en entrenamiento de SMOTE
SMOTE requiere que todas las features sean numéricas. Asegúrate de que las variables categóricas estén codificadas.

### Bajo rendimiento
- Reduce el tamaño del dataset para pruebas
- Usa menos estimadores en Random Forest
- Reduce epochs en DNN
- Considera usar GPU para TensorFlow

## Contacto y Soporte

Para preguntas sobre la investigación o el uso de esta aplicación, contacta al equipo de investigación.

## Licencia

Este proyecto es parte de una investigación académica. El uso de esta aplicación debe seguir las políticas institucionales y de privacidad de datos médicos.

---

**Versión:** 1.0.0  
**Última actualización:** 2024  
**Desarrollado para:** Investigación Clínica - Laboratorios CDMX
