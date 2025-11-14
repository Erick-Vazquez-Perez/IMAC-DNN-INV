"""
Módulo para evaluación de modelos.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    roc_auc_score, cohen_kappa_score
)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

def evaluate_model(model, X, y, model_type='sklearn', class_names=None):
    """
    Evalúa un modelo y retorna métricas completas.
    
    Args:
        model: Modelo entrenado
        X: Features
        y: Target verdadero
        model_type: 'sklearn' o 'keras'
        class_names: Lista de nombres de clases
    
    Returns:
        Diccionario con métricas de evaluación
    """
    # Hacer predicciones
    if model_type == 'keras':
        y_pred_proba = model.predict(X, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
    else:
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X)
    
    # Métricas básicas
    accuracy = accuracy_score(y, y_pred)
    
    # Métricas por clase
    precision_macro = precision_score(y, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y, y_pred, average='macro', zero_division=0)
    
    precision_weighted = precision_score(y, y_pred, average='weighted', zero_division=0)
    recall_weighted = recall_score(y, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y, y_pred, average='weighted', zero_division=0)
    
    # Matriz de confusión
    cm = confusion_matrix(y, y_pred)
    
    # Classification report
    if class_names is None:
        class_names = [f'Class_{i}' for i in range(len(np.unique(y)))]
    
    report = classification_report(y, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    
    # AUC-ROC para clasificación multiclase
    try:
        n_classes = len(np.unique(y))
        if n_classes == 2:
            auc_score = roc_auc_score(y, y_pred_proba[:, 1])
        else:
            auc_score = roc_auc_score(y, y_pred_proba, multi_class='ovr', average='macro')
    except:
        auc_score = None
    
    # Cohen's Kappa
    kappa = cohen_kappa_score(y, y_pred)
    
    metrics = {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'auc_roc': auc_score,
        'cohen_kappa': kappa,
        'confusion_matrix': cm,
        'classification_report': report,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    return metrics

def get_classification_report_df(report_dict, class_names=None):
    """
    Convierte classification report a DataFrame.
    
    Args:
        report_dict: Diccionario del classification report
        class_names: Lista de nombres de clases
    
    Returns:
        DataFrame con el reporte
    """
    # Extraer métricas por clase
    rows = []
    
    for key, value in report_dict.items():
        if key not in ['accuracy', 'macro avg', 'weighted avg']:
            if isinstance(value, dict):
                rows.append({
                    'Class': key,
                    'Precision': value['precision'],
                    'Recall': value['recall'],
                    'F1-Score': value['f1-score'],
                    'Support': value['support']
                })
    
    # Agregar promedios
    if 'macro avg' in report_dict:
        rows.append({
            'Class': 'Macro Avg',
            'Precision': report_dict['macro avg']['precision'],
            'Recall': report_dict['macro avg']['recall'],
            'F1-Score': report_dict['macro avg']['f1-score'],
            'Support': report_dict['macro avg']['support']
        })
    
    if 'weighted avg' in report_dict:
        rows.append({
            'Class': 'Weighted Avg',
            'Precision': report_dict['weighted avg']['precision'],
            'Recall': report_dict['weighted avg']['recall'],
            'F1-Score': report_dict['weighted avg']['f1-score'],
            'Support': report_dict['weighted avg']['support']
        })
    
    return pd.DataFrame(rows)

def calculate_roc_curves_multiclass(y_true, y_pred_proba, class_names):
    """
    Calcula curvas ROC para clasificación multiclase.
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred_proba: Probabilidades predichas
        class_names: Lista de nombres de clases
    
    Returns:
        Diccionario con curvas ROC por clase
    """
    n_classes = len(class_names)
    
    # Binarizar las etiquetas
    y_true_bin = label_binarize(y_true, classes=range(n_classes))
    
    # Calcular ROC y AUC para cada clase
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # Calcular micro-average
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_pred_proba.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    
    # Calcular macro-average
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
    
    return {
        'fpr': fpr,
        'tpr': tpr,
        'auc': roc_auc,
        'class_names': class_names,
        'n_classes': n_classes
    }

def compare_models(models_metrics, metric='accuracy'):
    """
    Compara múltiples modelos según una métrica.
    
    Args:
        models_metrics: Diccionario {nombre_modelo: métricas}
        metric: Métrica para comparar
    
    Returns:
        DataFrame con comparación de modelos
    """
    comparison = []
    
    for model_name, metrics in models_metrics.items():
        row = {'Model': model_name}
        
        # Agregar métricas comunes
        for key in ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 
                   'precision_weighted', 'recall_weighted', 'f1_weighted', 
                   'auc_roc', 'cohen_kappa']:
            if key in metrics:
                row[key] = metrics[key]
        
        comparison.append(row)
    
    df_comparison = pd.DataFrame(comparison)
    
    # Ordenar por la métrica especificada
    if metric in df_comparison.columns:
        df_comparison = df_comparison.sort_values(metric, ascending=False)
    
    return df_comparison

def get_misclassified_samples(X, y_true, y_pred, y_pred_proba, n_samples=50):
    """
    Obtiene muestras mal clasificadas.
    
    Args:
        X: Features
        y_true: Etiquetas verdaderas
        y_pred: Etiquetas predichas
        y_pred_proba: Probabilidades predichas
        n_samples: Número de muestras a retornar
    
    Returns:
        DataFrame con muestras mal clasificadas
    """
    # Identificar muestras mal clasificadas
    misclassified_mask = y_true != y_pred
    
    if isinstance(X, pd.DataFrame):
        X_misc = X[misclassified_mask].copy()
    else:
        X_misc = pd.DataFrame(X[misclassified_mask])
    
    y_true_misc = y_true[misclassified_mask]
    y_pred_misc = y_pred[misclassified_mask]
    y_proba_misc = y_pred_proba[misclassified_mask]
    
    # Obtener probabilidad máxima para cada predicción
    max_proba = np.max(y_proba_misc, axis=1)
    
    # Crear DataFrame
    misc_df = pd.DataFrame({
        'True_Class': y_true_misc,
        'Predicted_Class': y_pred_misc,
        'Max_Probability': max_proba
    })
    
    # Ordenar por probabilidad (casos con menor confianza primero)
    misc_df = misc_df.sort_values('Max_Probability')
    
    return misc_df.head(n_samples)

def get_uncertain_predictions(y_pred_proba, threshold=0.6, n_samples=50):
    """
    Obtiene predicciones con mayor incertidumbre.
    
    Args:
        y_pred_proba: Probabilidades predichas
        threshold: Umbral de probabilidad máxima
        n_samples: Número de muestras a retornar
    
    Returns:
        DataFrame con predicciones inciertas
    """
    max_proba = np.max(y_pred_proba, axis=1)
    predicted_class = np.argmax(y_pred_proba, axis=1)
    
    # Identificar predicciones inciertas
    uncertain_mask = max_proba < threshold
    
    uncertain_df = pd.DataFrame({
        'Sample_Index': np.where(uncertain_mask)[0],
        'Predicted_Class': predicted_class[uncertain_mask],
        'Max_Probability': max_proba[uncertain_mask]
    })
    
    # Ordenar por probabilidad (más inciertos primero)
    uncertain_df = uncertain_df.sort_values('Max_Probability')
    
    return uncertain_df.head(n_samples)

def calculate_metrics_per_class(y_true, y_pred, class_names):
    """
    Calcula métricas específicas para cada clase.
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred: Etiquetas predichas
        class_names: Lista de nombres de clases
    
    Returns:
        DataFrame con métricas por clase
    """
    metrics_per_class = []
    
    for i, class_name in enumerate(class_names):
        # Crear máscaras binarias para esta clase
        y_true_binary = (y_true == i).astype(int)
        y_pred_binary = (y_pred == i).astype(int)
        
        # Calcular métricas
        tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))
        tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))
        fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
        fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        metrics_per_class.append({
            'Class': class_name,
            'TP': tp,
            'TN': tn,
            'FP': fp,
            'FN': fn,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'Specificity': specificity,
            'Support': np.sum(y_true == i)
        })
    
    return pd.DataFrame(metrics_per_class)

def compare_with_traditional_method(y_true, y_pred_ml, y_pred_traditional, 
                                   class_names, method_names=['ML Model', 'Traditional']):
    """
    Compara modelo ML con método tradicional.
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred_ml: Predicciones del modelo ML
        y_pred_traditional: Predicciones del método tradicional
        class_names: Lista de nombres de clases
        method_names: Nombres de los métodos
    
    Returns:
        DataFrame con comparación
    """
    # Calcular métricas para ambos métodos
    metrics_ml = {
        'Method': method_names[0],
        'Accuracy': accuracy_score(y_true, y_pred_ml),
        'Precision': precision_score(y_true, y_pred_ml, average='weighted', zero_division=0),
        'Recall': recall_score(y_true, y_pred_ml, average='weighted', zero_division=0),
        'F1-Score': f1_score(y_true, y_pred_ml, average='weighted', zero_division=0),
        'Cohen_Kappa': cohen_kappa_score(y_true, y_pred_ml)
    }
    
    metrics_trad = {
        'Method': method_names[1],
        'Accuracy': accuracy_score(y_true, y_pred_traditional),
        'Precision': precision_score(y_true, y_pred_traditional, average='weighted', zero_division=0),
        'Recall': recall_score(y_true, y_pred_traditional, average='weighted', zero_division=0),
        'F1-Score': f1_score(y_true, y_pred_traditional, average='weighted', zero_division=0),
        'Cohen_Kappa': cohen_kappa_score(y_true, y_pred_traditional)
    }
    
    # Calcular mejora porcentual
    improvement = {
        'Method': 'Improvement (%)',
        'Accuracy': ((metrics_ml['Accuracy'] - metrics_trad['Accuracy']) / metrics_trad['Accuracy'] * 100) if metrics_trad['Accuracy'] > 0 else 0,
        'Precision': ((metrics_ml['Precision'] - metrics_trad['Precision']) / metrics_trad['Precision'] * 100) if metrics_trad['Precision'] > 0 else 0,
        'Recall': ((metrics_ml['Recall'] - metrics_trad['Recall']) / metrics_trad['Recall'] * 100) if metrics_trad['Recall'] > 0 else 0,
        'F1-Score': ((metrics_ml['F1-Score'] - metrics_trad['F1-Score']) / metrics_trad['F1-Score'] * 100) if metrics_trad['F1-Score'] > 0 else 0,
        'Cohen_Kappa': ((metrics_ml['Cohen_Kappa'] - metrics_trad['Cohen_Kappa']) / metrics_trad['Cohen_Kappa'] * 100) if metrics_trad['Cohen_Kappa'] > 0 else 0
    }
    
    comparison_df = pd.DataFrame([metrics_ml, metrics_trad, improvement])
    
    return comparison_df

def generate_evaluation_report(model, X_test, y_test, class_names, model_name, model_type='sklearn'):
    """
    Genera reporte completo de evaluación.
    
    Args:
        model: Modelo entrenado
        X_test: Features de test
        y_test: Target de test
        class_names: Lista de nombres de clases
        model_name: Nombre del modelo
        model_type: Tipo de modelo
    
    Returns:
        Diccionario con reporte completo
    """
    # Evaluar modelo
    metrics = evaluate_model(model, X_test, y_test, model_type=model_type, class_names=class_names)
    
    # Obtener métricas por clase
    metrics_per_class = calculate_metrics_per_class(y_test, metrics['y_pred'], class_names)
    
    # Obtener muestras mal clasificadas
    misclassified = get_misclassified_samples(
        X_test, y_test, metrics['y_pred'], metrics['y_pred_proba'], n_samples=50
    )
    
    # Obtener predicciones inciertas
    uncertain = get_uncertain_predictions(metrics['y_pred_proba'], threshold=0.6, n_samples=50)
    
    # Calcular curvas ROC
    roc_data = calculate_roc_curves_multiclass(y_test, metrics['y_pred_proba'], class_names)
    
    report = {
        'model_name': model_name,
        'overall_metrics': metrics,
        'metrics_per_class': metrics_per_class,
        'classification_report_df': get_classification_report_df(metrics['classification_report'], class_names),
        'misclassified_samples': misclassified,
        'uncertain_predictions': uncertain,
        'roc_curves': roc_data
    }
    
    return report
