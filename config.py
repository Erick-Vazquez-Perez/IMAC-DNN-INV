"""
Configuración centralizada para la aplicación de análisis de ML en diagnóstico de enfermedades autoinmunes.
"""

# Información del proyecto
PROJECT_INFO = {
    'title': 'Sistema de ML para Diagnóstico de Enfermedades Autoinmunes',
    'subtitle': 'Evaluación de confiabilidad en laboratorios clínicos de CDMX',
    'institution': 'Investigación Clínica - Laboratorios CDMX',
    'version': '1.0.0'
}

# Variables del dataset
DEMOGRAPHIC_VARS = ['patient_id', 'age', 'ptnt_sex']

BIOMARKERS = [
    'ana_valor', 'anti_dsdna_valor', 'rf_valor', 'anti_ccp_valor', 
    'anti_tpo_valor', 'anti_tiroglobulina_valor', 'anti_ssa_ro_valor', 
    'anti_ssb_la_valor', 'anti_sm_valor', 'anti_rnp_valor', 
    'anti_scl70_valor', 'anti_centromero_valor', 'anti_jo1_valor', 
    'anca_c_valor', 'anca_p_valor', 'anti_pr3_valor', 'anti_mpo_valor', 
    'complement_c3', 'complement_c4', 'vsg', 'pcr', 
    'anti_cardiolipin_igg', 'anti_cardiolipin_igm', 'anti_b2gp1_igg', 
    'anti_b2gp1_igm', 'anticoagulant_lupus', 'anti_histonas_valor', 
    'anti_nucleosome_valor', 'anti_chromatin_valor', 'crioglobulines', 
    'creatinine', 'bun', 'albumine', 'globulines', 'igg_total', 
    'iga_total', 'igm_total', 'anti_peptide_citrulline', 'anti_mcv', 
    'patron_ifi_ana'
]

KEY_BIOMARKERS = [
    'ana_valor', 'anti_dsdna_valor', 'rf_valor', 'anti_ccp_valor',
    'anti_tpo_valor', 'anti_tiroglobulina_valor', 'anti_ssa_ro_valor',
    'anti_ssb_la_valor', 'complement_c3', 'complement_c4'
]

TECHNICAL_VARS = [
    'il_equip', 'processing_date', 'processing_time', 'rctv_lot',
    'qa_ctrl_il', 'qa_ctrl_extrn', 'operator_id', 'laboratory_id',
    'sample_type', 'hris_processing'
]

DIAGNOSTIC_VARS = [
    'actual_intrp', 'fnl_diag', 'diag_date', 'diag_mthd', 'eqp_location'
]

# Variable objetivo y clases
TARGET_VAR = 'fnl_diag'
TARGET_CLASSES = [
    'Lupus Eritematoso Sistémico',
    'Artritis Reumatoide',
    'Síndrome de Sjögren',
    'Tiroiditis de Hashimoto',
    'Negativo'
]

COMPARISON_VAR = 'actual_intrp'
INTERPRETATION_CLASSES = ['Negativo', 'Indeterminado', 'Positivo']

# Paleta de colores profesional (médica)
COLOR_PALETTE = {
    'primary': '#1f77b4',      # Azul
    'secondary': '#2ca02c',    # Verde
    'accent': '#d62728',       # Rojo
    'warning': '#ff7f0e',      # Naranja
    'info': '#17becf',         # Cian
    'success': '#2ca02c',      # Verde
    'error': '#d62728',        # Rojo
    'neutral': '#7f7f7f',      # Gris
}

DISEASE_COLORS = {
    'Lupus Eritematoso Sistémico': '#e74c3c',
    'Artritis Reumatoide': '#3498db',
    'Síndrome de Sjögren': '#9b59b6',
    'Tiroiditis de Hashimoto': '#f39c12',
    'Negativo': '#2ecc71'
}

# Configuración de modelos por defecto
DEFAULT_HYPERPARAMS = {
    'random_forest': {
        'n_estimators': 200,
        'max_depth': 20,
        'min_samples_split': 2,
        'min_samples_leaf': 1,
        'class_weight': 'balanced',
        'random_state': 42,
        'n_jobs': -1
    },
    'svm': {
        'kernel': 'rbf',
        'C': 1.0,
        'gamma': 'scale',
        'class_weight': 'balanced',
        'random_state': 42,
        'probability': True
    },
    'dnn': {
        'hidden_layers': [128, 64, 32],
        'activation': 'relu',
        'dropout_rate': 0.3,
        'learning_rate': 0.001,
        'batch_size': 32,
        'epochs': 50,
        'early_stopping_patience': 10,
        'validation_split': 0.2
    }
}

# Rangos de referencia para biomarcadores principales
BIOMARKER_RANGES = {
    'ana_valor': {'min': 0, 'max': 10, 'unit': 'U/mL', 'normal_max': 1.0},
    'anti_dsdna_valor': {'min': 0, 'max': 300, 'unit': 'IU/mL', 'normal_max': 20},
    'rf_valor': {'min': 0, 'max': 500, 'unit': 'IU/mL', 'normal_max': 20},
    'anti_ccp_valor': {'min': 0, 'max': 500, 'unit': 'U/mL', 'normal_max': 20},
    'anti_tpo_valor': {'min': 0, 'max': 1000, 'unit': 'IU/mL', 'normal_max': 35},
    'anti_tiroglobulina_valor': {'min': 0, 'max': 500, 'unit': 'IU/mL', 'normal_max': 40},
    'complement_c3': {'min': 0.5, 'max': 2.0, 'unit': 'g/L', 'normal_min': 0.9, 'normal_max': 1.8},
    'complement_c4': {'min': 0.1, 'max': 0.6, 'unit': 'g/L', 'normal_min': 0.16, 'normal_max': 0.47},
    'vsg': {'min': 0, 'max': 100, 'unit': 'mm/h', 'normal_max': 20},
    'pcr': {'min': 0, 'max': 50, 'unit': 'mg/L', 'normal_max': 5}
}

# Configuración de división de datos
TRAIN_TEST_SPLIT = {
    'train_size': 0.70,
    'val_size': 0.15,
    'test_size': 0.15,
    'random_state': 42,
    'stratify': True
}

# Directorios
MODELS_DIR = 'models'
DATA_DIR = 'data'
RESULTS_DIR = 'results'
LOGS_DIR = 'logs'

# Configuración de visualización
PLOT_CONFIG = {
    'figure_size': (10, 6),
    'dpi': 100,
    'style': 'seaborn-v0_8-darkgrid',
    'font_size': 10
}

# Umbrales
OUTLIER_THRESHOLD = {
    'z_score': 3,
    'iqr_multiplier': 1.5
}

CORRELATION_THRESHOLD = 0.8
IMBALANCE_THRESHOLD = 0.3  # Si alguna clase tiene menos del 30% de la moda

# Mensajes de ayuda
HELP_MESSAGES = {
    'missing_values': 'Los valores faltantes pueden afectar el rendimiento del modelo. Se recomienda imputación.',
    'outliers': 'Los outliers pueden sesgar el entrenamiento. Considere winsorización o eliminación.',
    'imbalance': 'El desbalance de clases puede causar sesgo hacia la clase mayoritaria. Use SMOTE o ponderación.',
    'normalization': 'La normalización mejora la convergencia de modelos como SVM y redes neuronales.'
}
