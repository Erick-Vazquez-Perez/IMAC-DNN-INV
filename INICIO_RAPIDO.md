# GUÍA RÁPIDA DE INICIO

## Instalación y Configuración

### 1. Instalar dependencias
```powershell
pip install -r requirements.txt
```

### 2. Generar datos de prueba (opcional)
```powershell
python generate_test_data.py
```
Esto creará un archivo `data/dataset_prueba.csv` con 5,000 registros sintéticos.

### 3. Iniciar la aplicación
```powershell
streamlit run app.py
```

La aplicación se abrirá automáticamente en tu navegador en `http://localhost:8501`

## Uso Básico

### PASO 1: Análisis Exploratorio
1. Ve a "Análisis Exploratorio" en el sidebar
2. Carga tu dataset CSV o Excel
3. Explora las diferentes pestañas:
   - Información General
   - Calidad de Datos
   - Variables Demográficas
   - Variable Objetivo
   - Biomarcadores
   - Análisis Temporal
   - Variables Técnicas
   - Análisis Multivariado

### PASO 2: Entrenamiento
1. Ve a "Entrenamiento" en el sidebar
2. Configura el preprocesamiento:
   - Manejo de valores faltantes: `median` (recomendado)
   - Manejo de outliers: `keep` o `winsorize`
   - Normalización: `standard` (recomendado para DNN/SVM)
   - Balanceo de clases: `smote` (si hay desbalance)
3. Haz clic en "Ejecutar Preprocesamiento"
4. Configura los modelos a entrenar (puedes usar valores por defecto)
5. Haz clic en "Iniciar Entrenamiento"
6. Espera a que termine (1-20 minutos dependiendo del modelo)

### PASO 3: Evaluación
1. Ve a "Evaluación" en el sidebar
2. Explora las pestañas:
   - **Evaluación Individual**: Métricas, matriz de confusión, curvas ROC
   - **Comparación de Modelos**: Tabla y gráficos comparativos
   - **Comparación con Método Tradicional**: vs interpretación actual
   - **Análisis de Errores**: Casos mal clasificados y predicciones inciertas

### PASO 4: Predicción
1. Ve a "Predicción" en el sidebar
2. Opciones:
   - **Predicción Individual**: Ingresa valores manualmente
   - **Predicción por Lote**: Carga archivo CSV/Excel con múltiples casos
3. Obtén resultados con probabilidades por clase
4. Descarga resultados (opción por lote)

## Estructura de Archivos Generados

```
IMAC DNN INV/
├── models/          # Modelos entrenados (.pkl, .h5)
├── data/           # Datasets procesados
├── results/        # Resultados exportados
└── logs/           # Logs de la aplicación
```

## Configuración Recomendada

### Para Dataset Pequeño (<10,000 registros)
- Random Forest: 100 estimadores, profundidad 15
- SVM: kernel RBF, C=1.0
- DNN: 2 capas [64, 32], 30 epochs

### Para Dataset Grande (>10,000 registros)
- Random Forest: 200 estimadores, profundidad 20
- SVM: kernel RBF, C=1.0, considerar linear si es muy lento
- DNN: 3 capas [128, 64, 32], 50 epochs con early stopping

## Solución de Problemas Comunes

### Error: "Módulo no encontrado"
```powershell
pip install -r requirements.txt --upgrade
```

### Error: TensorFlow no funciona
```powershell
pip uninstall tensorflow
pip install tensorflow==2.13.0
```

### La aplicación está lenta
- Reduce el tamaño del dataset para pruebas
- Usa menos estimadores en Random Forest
- Reduce epochs en DNN
- Cierra otras aplicaciones

### Error: "Variable objetivo no encontrada"
Asegúrate de que tu dataset tenga la columna `fnl_diag` con los diagnósticos:
- Lupus Eritematoso Sistémico
- Artritis Reumatoide
- Síndrome de Sjögren
- Tiroiditis de Hashimoto
- Negativo

## Notas Importantes

1. **Primera vez usando la app**: Usa el dataset de prueba generado con `generate_test_data.py`

2. **Datos reales**: Asegúrate de que tu dataset tenga las 58 variables especificadas en README.md

3. **Tiempo de entrenamiento**:
   - Random Forest: 1-3 min
   - SVM: 5-15 min (puede ser más con muchos datos)
   - DNN: 5-20 min

4. **Memoria**: Se recomienda al menos 4GB RAM, 8GB ideal

5. **GPU (opcional)**: TensorFlow usará GPU automáticamente si está disponible

## Contacto

Para problemas o preguntas, revisa el README.md completo o contacta al equipo de investigación.

---
**¡Listo para comenzar!** Ejecuta `streamlit run app.py` y explora la aplicación.
