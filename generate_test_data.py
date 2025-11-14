"""
Script para generar datos de prueba para la aplicación de ML.
Este script genera un dataset sintético que simula los datos de enfermedades autoinmunes.

NOTA: Este es un dataset de EJEMPLO para probar la aplicación.
Para uso en investigación, debes usar datos reales del laboratorio.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Configuración
np.random.seed(42)
random.seed(42)

N_SAMPLES = 5000  # Reducido para pruebas rápidas (usar 50000 para dataset completo)

print(f"Generando dataset de prueba con {N_SAMPLES} registros...")

# Variables demográficas
patient_ids = [f"PAT{str(i).zfill(6)}" for i in range(1, N_SAMPLES + 1)]
ages = np.random.normal(45, 15, N_SAMPLES).clip(18, 85).astype(int)
sexes = np.random.choice(['M', 'F'], N_SAMPLES, p=[0.3, 0.7])

# Diagnósticos finales
diagnoses = [
    'Lupus Eritematoso Sistémico',
    'Artritis Reumatoide',
    'Síndrome de Sjögren',
    'Tiroiditis de Hashimoto',
    'Negativo'
]
diagnosis_probs = [0.15, 0.25, 0.20, 0.15, 0.25]
final_diagnoses = np.random.choice(diagnoses, N_SAMPLES, p=diagnosis_probs)

# Crear DataFrame base
df = pd.DataFrame({
    'patient_id': patient_ids,
    'age': ages,
    'ptnt_sex': sexes,
    'fnl_diag': final_diagnoses
})

# Función para generar biomarcadores basados en diagnóstico
def generate_biomarkers(diagnosis):
    """Genera valores de biomarcadores basados en el diagnóstico."""
    
    if diagnosis == 'Lupus Eritematoso Sistémico':
        return {
            'ana_valor': np.random.exponential(3) + 1,
            'anti_dsdna_valor': np.random.exponential(50) + 20,
            'rf_valor': np.random.exponential(15) + 5,
            'anti_ccp_valor': np.random.exponential(10) + 2,
            'anti_tpo_valor': np.random.exponential(20) + 5,
            'anti_tiroglobulina_valor': np.random.exponential(15) + 5,
            'anti_ssa_ro_valor': np.random.exponential(30) + 10,
            'anti_ssb_la_valor': np.random.exponential(20) + 5,
            'anti_sm_valor': np.random.exponential(25) + 5,
            'anti_rnp_valor': np.random.exponential(30) + 10,
            'complement_c3': np.random.normal(0.7, 0.2).clip(0.4, 1.5),
            'complement_c4': np.random.normal(0.12, 0.05).clip(0.05, 0.4),
            'vsg': np.random.exponential(30) + 20,
            'pcr': np.random.exponential(10) + 5,
        }
    
    elif diagnosis == 'Artritis Reumatoide':
        return {
            'ana_valor': np.random.exponential(1) + 0.5,
            'anti_dsdna_valor': np.random.exponential(10) + 2,
            'rf_valor': np.random.exponential(80) + 40,
            'anti_ccp_valor': np.random.exponential(100) + 50,
            'anti_tpo_valor': np.random.exponential(20) + 5,
            'anti_tiroglobulina_valor': np.random.exponential(15) + 5,
            'anti_ssa_ro_valor': np.random.exponential(10) + 2,
            'anti_ssb_la_valor': np.random.exponential(10) + 2,
            'anti_sm_valor': np.random.exponential(10) + 2,
            'anti_rnp_valor': np.random.exponential(10) + 2,
            'complement_c3': np.random.normal(1.3, 0.2).clip(0.8, 2.0),
            'complement_c4': np.random.normal(0.30, 0.08).clip(0.15, 0.5),
            'vsg': np.random.exponential(40) + 30,
            'pcr': np.random.exponential(15) + 10,
        }
    
    elif diagnosis == 'Síndrome de Sjögren':
        return {
            'ana_valor': np.random.exponential(2.5) + 1,
            'anti_dsdna_valor': np.random.exponential(12) + 3,
            'rf_valor': np.random.exponential(25) + 10,
            'anti_ccp_valor': np.random.exponential(12) + 3,
            'anti_tpo_valor': np.random.exponential(20) + 5,
            'anti_tiroglobulina_valor': np.random.exponential(15) + 5,
            'anti_ssa_ro_valor': np.random.exponential(50) + 30,
            'anti_ssb_la_valor': np.random.exponential(40) + 20,
            'anti_sm_valor': np.random.exponential(10) + 2,
            'anti_rnp_valor': np.random.exponential(15) + 5,
            'complement_c3': np.random.normal(1.1, 0.2).clip(0.7, 1.8),
            'complement_c4': np.random.normal(0.25, 0.07).clip(0.12, 0.45),
            'vsg': np.random.exponential(25) + 15,
            'pcr': np.random.exponential(8) + 3,
        }
    
    elif diagnosis == 'Tiroiditis de Hashimoto':
        return {
            'ana_valor': np.random.exponential(1) + 0.3,
            'anti_dsdna_valor': np.random.exponential(8) + 1,
            'rf_valor': np.random.exponential(12) + 3,
            'anti_ccp_valor': np.random.exponential(8) + 1,
            'anti_tpo_valor': np.random.exponential(200) + 100,
            'anti_tiroglobulina_valor': np.random.exponential(100) + 50,
            'anti_ssa_ro_valor': np.random.exponential(10) + 2,
            'anti_ssb_la_valor': np.random.exponential(10) + 2,
            'anti_sm_valor': np.random.exponential(8) + 1,
            'anti_rnp_valor': np.random.exponential(10) + 2,
            'complement_c3': np.random.normal(1.2, 0.2).clip(0.8, 1.8),
            'complement_c4': np.random.normal(0.28, 0.08).clip(0.15, 0.45),
            'vsg': np.random.exponential(15) + 5,
            'pcr': np.random.exponential(5) + 1,
        }
    
    else:  # Negativo
        return {
            'ana_valor': np.random.exponential(0.5) + 0.1,
            'anti_dsdna_valor': np.random.exponential(5) + 0.5,
            'rf_valor': np.random.exponential(8) + 1,
            'anti_ccp_valor': np.random.exponential(5) + 0.5,
            'anti_tpo_valor': np.random.exponential(15) + 2,
            'anti_tiroglobulina_valor': np.random.exponential(12) + 2,
            'anti_ssa_ro_valor': np.random.exponential(5) + 0.5,
            'anti_ssb_la_valor': np.random.exponential(5) + 0.5,
            'anti_sm_valor': np.random.exponential(5) + 0.5,
            'anti_rnp_valor': np.random.exponential(5) + 0.5,
            'complement_c3': np.random.normal(1.3, 0.15).clip(0.9, 1.8),
            'complement_c4': np.random.normal(0.30, 0.07).clip(0.16, 0.47),
            'vsg': np.random.exponential(10) + 2,
            'pcr': np.random.exponential(3) + 0.5,
        }

# Generar biomarcadores para cada paciente
print("Generando biomarcadores principales...")
biomarkers_data = []
for diag in df['fnl_diag']:
    biomarkers_data.append(generate_biomarkers(diag))

biomarkers_df = pd.DataFrame(biomarkers_data)

# Agregar biomarcadores adicionales con valores aleatorios
print("Generando biomarcadores adicionales...")
additional_biomarkers = {
    'anti_scl70_valor': np.random.exponential(10, N_SAMPLES) + 1,
    'anti_centromero_valor': np.random.exponential(10, N_SAMPLES) + 1,
    'anti_jo1_valor': np.random.exponential(10, N_SAMPLES) + 1,
    'anca_c_valor': np.random.exponential(8, N_SAMPLES) + 0.5,
    'anca_p_valor': np.random.exponential(8, N_SAMPLES) + 0.5,
    'anti_pr3_valor': np.random.exponential(10, N_SAMPLES) + 1,
    'anti_mpo_valor': np.random.exponential(10, N_SAMPLES) + 1,
    'anti_cardiolipin_igg': np.random.exponential(12, N_SAMPLES) + 2,
    'anti_cardiolipin_igm': np.random.exponential(12, N_SAMPLES) + 2,
    'anti_b2gp1_igg': np.random.exponential(10, N_SAMPLES) + 1,
    'anti_b2gp1_igm': np.random.exponential(10, N_SAMPLES) + 1,
    'anticoagulant_lupus': np.random.exponential(8, N_SAMPLES) + 0.5,
    'anti_histonas_valor': np.random.exponential(10, N_SAMPLES) + 1,
    'anti_nucleosome_valor': np.random.exponential(10, N_SAMPLES) + 1,
    'anti_chromatin_valor': np.random.exponential(10, N_SAMPLES) + 1,
    'crioglobulines': np.random.exponential(5, N_SAMPLES) + 0.2,
    'creatinine': np.random.normal(1.0, 0.3, N_SAMPLES).clip(0.5, 2.5),
    'bun': np.random.normal(15, 5, N_SAMPLES).clip(5, 40),
    'albumine': np.random.normal(4.0, 0.5, N_SAMPLES).clip(2.5, 5.5),
    'globulines': np.random.normal(2.5, 0.5, N_SAMPLES).clip(1.5, 4.0),
    'igg_total': np.random.normal(1000, 200, N_SAMPLES).clip(500, 2000),
    'iga_total': np.random.normal(200, 50, N_SAMPLES).clip(80, 500),
    'igm_total': np.random.normal(100, 30, N_SAMPLES).clip(40, 300),
    'anti_peptide_citrulline': np.random.exponential(15, N_SAMPLES) + 2,
    'anti_mcv': np.random.exponential(12, N_SAMPLES) + 2,
    'patron_ifi_ana': np.random.choice(['Homogéneo', 'Moteado', 'Nucleolar', 'Periférico', 'Negativo'], 
                                       N_SAMPLES, p=[0.2, 0.25, 0.15, 0.15, 0.25])
}

for col, values in additional_biomarkers.items():
    biomarkers_df[col] = values

# Combinar con datos base
df = pd.concat([df, biomarkers_df], axis=1)

# Variables técnicas
print("Generando variables técnicas...")
start_date = datetime(2022, 1, 1)
end_date = datetime(2024, 11, 1)

df['processing_date'] = [start_date + timedelta(days=random.randint(0, (end_date - start_date).days)) 
                         for _ in range(N_SAMPLES)]
df['processing_time'] = [f"{random.randint(7, 20):02d}:{random.randint(0, 59):02d}" 
                        for _ in range(N_SAMPLES)]

df['il_equip'] = np.random.choice(['Equipo_A', 'Equipo_B', 'Equipo_C', 'Equipo_D', 'Equipo_E'], 
                                   N_SAMPLES, p=[0.3, 0.25, 0.2, 0.15, 0.1])
df['rctv_lot'] = [f"LOT{random.randint(1000, 9999)}" for _ in range(N_SAMPLES)]
df['qa_ctrl_il'] = np.random.choice(['Aprobado', 'Rechazado'], N_SAMPLES, p=[0.95, 0.05])
df['qa_ctrl_extrn'] = np.random.choice(['Aprobado', 'Rechazado'], N_SAMPLES, p=[0.97, 0.03])
df['operator_id'] = [f"OP{random.randint(100, 999)}" for _ in range(N_SAMPLES)]
df['laboratory_id'] = [f"LAB{random.randint(1, 50):03d}" for _ in range(N_SAMPLES)]
df['sample_type'] = np.random.choice(['Suero', 'Plasma'], N_SAMPLES, p=[0.8, 0.2])
df['hris_processing'] = np.random.normal(45, 10, N_SAMPLES).clip(20, 90)

# Variables diagnósticas adicionales
print("Generando variables diagnósticas...")

# Interpretación actual (basada en diagnóstico pero con algo de ruido)
def get_interpretation(diagnosis):
    if diagnosis == 'Negativo':
        return np.random.choice(['Negativo', 'Indeterminado'], p=[0.85, 0.15])
    else:
        return np.random.choice(['Positivo', 'Indeterminado', 'Negativo'], p=[0.75, 0.20, 0.05])

df['actual_intrp'] = df['fnl_diag'].apply(get_interpretation)

df['diag_date'] = df['processing_date'] + pd.to_timedelta(np.random.randint(1, 30, N_SAMPLES), unit='D')
df['diag_mthd'] = np.random.choice(['Clínico', 'Laboratorio', 'Mixto'], N_SAMPLES, p=[0.3, 0.4, 0.3])

# Alcaldías de CDMX
alcaldias = [
    'Álvaro Obregón', 'Azcapotzalco', 'Benito Juárez', 'Coyoacán',
    'Cuajimalpa', 'Cuauhtémoc', 'Gustavo A. Madero', 'Iztacalco',
    'Iztapalapa', 'Magdalena Contreras', 'Miguel Hidalgo', 'Milpa Alta',
    'Tláhuac', 'Tlalpan', 'Venustiano Carranza', 'Xochimilco'
]
df['eqp_location'] = np.random.choice(alcaldias, N_SAMPLES)

# Introducir algunos valores faltantes aleatorios (5-10%)
print("Introduciendo valores faltantes...")
biomarker_cols = [col for col in df.columns if 'valor' in col.lower() or col in 
                 ['complement_c3', 'complement_c4', 'vsg', 'pcr', 'creatinine', 'bun']]

for col in biomarker_cols:
    if np.random.random() < 0.5:  # 50% de columnas tendrán faltantes
        missing_indices = np.random.choice(df.index, size=int(len(df) * np.random.uniform(0.02, 0.08)), replace=False)
        df.loc[missing_indices, col] = np.nan

print(f"Dataset generado: {df.shape[0]} filas, {df.shape[1]} columnas")

# Guardar dataset
output_file = 'data/dataset_prueba.csv'
df.to_csv(output_file, index=False)
print(f"\nDataset guardado en: {output_file}")

# Mostrar resumen
print("\n=== RESUMEN DEL DATASET ===")
print(f"Total de registros: {len(df):,}")
print(f"Total de variables: {len(df.columns)}")
print(f"\nDistribución de diagnósticos:")
print(df['fnl_diag'].value_counts())
print(f"\nDistribución de interpretación actual:")
print(df['actual_intrp'].value_counts())
print(f"\nValores faltantes totales: {df.isnull().sum().sum()}")
print(f"Porcentaje de completitud: {(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.2f}%")

print("\n¡Dataset de prueba generado exitosamente!")
print("Puedes cargarlo en la aplicación Streamlit para probar todas las funcionalidades.")
