"""
Módulo para visualizaciones.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import config

# Configurar estilo
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10

def plot_missing_values(missing_df):
    """
    Grafica valores faltantes.
    
    Args:
        missing_df: DataFrame con información de valores faltantes
    
    Returns:
        Figura de matplotlib
    """
    if len(missing_df) == 0:
        fig, ax = plt.subplots(figsize=(10, 2))
        ax.text(0.5, 0.5, 'No hay valores faltantes', ha='center', va='center', fontsize=14)
        ax.axis('off')
        return fig
    
    fig, ax = plt.subplots(figsize=(12, max(6, len(missing_df) * 0.3)))
    
    # Limitar a top 20
    plot_df = missing_df.head(20)
    
    bars = ax.barh(plot_df['Column'], plot_df['Missing_Percentage'], 
                   color=config.COLOR_PALETTE['primary'])
    
    # Agregar etiquetas
    for i, (idx, row) in enumerate(plot_df.iterrows()):
        ax.text(row['Missing_Percentage'] + 0.5, i, 
               f"{row['Missing_Percentage']:.1f}% ({int(row['Missing_Count'])})",
               va='center', fontsize=9)
    
    ax.set_xlabel('Porcentaje de Valores Faltantes (%)')
    ax.set_ylabel('Variable')
    ax.set_title('Top 20 Variables con Valores Faltantes')
    ax.invert_yaxis()
    plt.tight_layout()
    
    return fig

def plot_age_distribution(df, age_col='age'):
    """
    Grafica distribución de edad.
    
    Args:
        df: DataFrame
        age_col: Nombre de la columna de edad
    
    Returns:
        Figura de matplotlib
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Histograma con KDE
    ax.hist(df[age_col].dropna(), bins=30, density=True, alpha=0.7, 
           color=config.COLOR_PALETTE['primary'], edgecolor='black')
    
    # KDE
    df[age_col].dropna().plot(kind='kde', ax=ax, color=config.COLOR_PALETTE['accent'], 
                              linewidth=2, label='KDE')
    
    ax.set_xlabel('Edad (años)')
    ax.set_ylabel('Densidad')
    ax.set_title('Distribución de Edad')
    ax.legend()
    plt.tight_layout()
    
    return fig

def plot_class_distribution(distribution_df, target_col='fnl_diag'):
    """
    Grafica distribución de clases.
    
    Args:
        distribution_df: DataFrame con distribución de clases
        target_col: Nombre de la variable objetivo
    
    Returns:
        Tupla de 2 figuras (barras y pie)
    """
    # Gráfico de barras
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    
    colors = [config.DISEASE_COLORS.get(cls, config.COLOR_PALETTE['primary']) 
             for cls in distribution_df['Class']]
    
    bars = ax1.bar(range(len(distribution_df)), distribution_df['Count'], 
                   color=colors, edgecolor='black')
    
    ax1.set_xticks(range(len(distribution_df)))
    ax1.set_xticklabels(distribution_df['Class'], rotation=45, ha='right')
    ax1.set_ylabel('Frecuencia')
    ax1.set_title(f'Distribución de {target_col}')
    
    # Agregar etiquetas con porcentajes
    for i, (idx, row) in enumerate(distribution_df.iterrows()):
        ax1.text(i, row['Count'] + max(distribution_df['Count']) * 0.01, 
                f"{row['Percentage']:.1f}%", ha='center', va='bottom')
    
    plt.tight_layout()
    
    # Gráfico de pie
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    
    ax2.pie(distribution_df['Count'], labels=distribution_df['Class'], 
           autopct='%1.1f%%', colors=colors, startangle=90)
    ax2.set_title(f'Distribución de {target_col}')
    
    return fig1, fig2

def plot_correlation_matrix(corr_matrix, title='Matriz de Correlación'):
    """
    Grafica matriz de correlación.
    
    Args:
        corr_matrix: Matriz de correlación
        title: Título del gráfico
    
    Returns:
        Figura de matplotlib
    """
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Limitar a primeras 30 variables si hay muchas
    if len(corr_matrix) > 30:
        corr_matrix = corr_matrix.iloc[:30, :30]
    
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0,
               vmin=-1, vmax=1, square=True, ax=ax, cbar_kws={'label': 'Correlación'})
    
    ax.set_title(title)
    plt.tight_layout()
    
    return fig

def plot_boxplots_by_class(df, biomarker_cols, target_col, class_names):
    """
    Crea boxplots de biomarcadores por clase.
    
    Args:
        df: DataFrame
        biomarker_cols: Lista de columnas de biomarcadores
        target_col: Columna objetivo
        class_names: Nombres de clases
    
    Returns:
        Lista de figuras
    """
    figures = []
    
    # Limitar a top 10 biomarcadores
    for biomarker in biomarker_cols[:10]:
        if biomarker not in df.columns:
            continue
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Preparar datos
        plot_data = df[[biomarker, target_col]].dropna()
        
        # Crear boxplot
        colors_list = [config.DISEASE_COLORS.get(cls, config.COLOR_PALETTE['primary']) 
                      for cls in class_names]
        
        box_parts = ax.boxplot([plot_data[plot_data[target_col] == cls][biomarker].values 
                                for cls in class_names],
                               labels=class_names, patch_artist=True)
        
        # Colorear boxes
        for patch, color in zip(box_parts['boxes'], colors_list):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_ylabel(biomarker)
        ax.set_title(f'Distribución de {biomarker} por Diagnóstico')
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        plt.tight_layout()
        
        figures.append((biomarker, fig))
    
    return figures

def plot_confusion_matrix(cm, class_names, normalize=False, title='Matriz de Confusión'):
    """
    Grafica matriz de confusión.
    
    Args:
        cm: Matriz de confusión
        class_names: Nombres de clases
        normalize: Si normalizar la matriz
        title: Título del gráfico
    
    Returns:
        Figura de matplotlib
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2%'
    else:
        fmt = 'd'
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
               xticklabels=class_names, yticklabels=class_names,
               ax=ax, cbar_kws={'label': 'Proporción' if normalize else 'Cantidad'})
    
    ax.set_ylabel('Clase Verdadera')
    ax.set_xlabel('Clase Predicha')
    ax.set_title(title)
    plt.tight_layout()
    
    return fig

def plot_roc_curves(roc_data, title='Curvas ROC'):
    """
    Grafica curvas ROC para clasificación multiclase.
    
    Args:
        roc_data: Diccionario con datos de ROC
        title: Título del gráfico
    
    Returns:
        Figura de matplotlib
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    fpr = roc_data['fpr']
    tpr = roc_data['tpr']
    roc_auc = roc_data['auc']
    class_names = roc_data['class_names']
    n_classes = roc_data['n_classes']
    
    # Colores
    colors = plt.cm.Set3(np.linspace(0, 1, n_classes))
    
    # Plot para cada clase
    for i, color in zip(range(n_classes), colors):
        ax.plot(fpr[i], tpr[i], color=color, lw=2,
               label=f'{class_names[i]} (AUC = {roc_auc[i]:.3f})')
    
    # Plot micro-average
    ax.plot(fpr["micro"], tpr["micro"], 'k--', lw=2,
           label=f'Micro-average (AUC = {roc_auc["micro"]:.3f})')
    
    # Plot macro-average
    ax.plot(fpr["macro"], tpr["macro"], 'b--', lw=2,
           label=f'Macro-average (AUC = {roc_auc["macro"]:.3f})')
    
    # Línea diagonal
    ax.plot([0, 1], [0, 1], 'r--', lw=1, label='Azar')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Tasa de Falsos Positivos')
    ax.set_ylabel('Tasa de Verdaderos Positivos')
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return fig

def plot_feature_importance(importance_df, top_n=20, title='Importancia de Características'):
    """
    Grafica importancia de características.
    
    Args:
        importance_df: DataFrame con importancia de features
        top_n: Número de features a mostrar
        title: Título del gráfico
    
    Returns:
        Figura de matplotlib
    """
    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
    
    # Top N features
    plot_df = importance_df.head(top_n)
    
    bars = ax.barh(range(len(plot_df)), plot_df['Importance'],
                  color=config.COLOR_PALETTE['secondary'])
    
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df['Feature'])
    ax.set_xlabel('Importancia')
    ax.set_title(title)
    ax.invert_yaxis()
    
    # Agregar valores
    for i, (idx, row) in enumerate(plot_df.iterrows()):
        ax.text(row['Importance'], i, f" {row['Importance']:.4f}", 
               va='center', fontsize=9)
    
    plt.tight_layout()
    
    return fig

def plot_model_comparison(comparison_df, metric='accuracy'):
    """
    Grafica comparación entre modelos.
    
    Args:
        comparison_df: DataFrame con comparación de modelos
        metric: Métrica a comparar
    
    Returns:
        Figura de matplotlib
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    metrics_to_plot = ['accuracy', 'precision_weighted', 'recall_weighted', 
                      'f1_weighted', 'auc_roc']
    
    # Filtrar métricas disponibles
    available_metrics = [m for m in metrics_to_plot if m in comparison_df.columns]
    
    x = np.arange(len(comparison_df))
    width = 0.15
    
    for i, metric in enumerate(available_metrics):
        offset = width * (i - len(available_metrics) / 2)
        ax.bar(x + offset, comparison_df[metric], width, 
              label=metric.replace('_', ' ').title())
    
    ax.set_ylabel('Score')
    ax.set_title('Comparación de Modelos')
    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df['Model'])
    ax.legend()
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    return fig

def plot_training_history(history):
    """
    Grafica historial de entrenamiento de red neuronal.
    
    Args:
        history: Historial de entrenamiento (dict con 'loss', 'accuracy', etc.)
    
    Returns:
        Figura de matplotlib
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    epochs = range(1, len(history['loss']) + 1)
    ax1.plot(epochs, history['loss'], 'b-', label='Training Loss', linewidth=2)
    if 'val_loss' in history:
        ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Pérdida durante el Entrenamiento')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy
    ax2.plot(epochs, history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
    if 'val_accuracy' in history:
        ax2.plot(epochs, history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Precisión durante el Entrenamiento')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    return fig

def plot_temporal_distribution(df, date_col='processing_date'):
    """
    Grafica distribución temporal de casos.
    
    Args:
        df: DataFrame
        date_col: Columna de fecha
    
    Returns:
        Figura de matplotlib
    """
    df_temp = df.copy()
    
    # Convertir a datetime si no lo es
    if not pd.api.types.is_datetime64_any_dtype(df_temp[date_col]):
        df_temp[date_col] = pd.to_datetime(df_temp[date_col], errors='coerce')
    
    # Agrupar por mes
    df_temp['year_month'] = df_temp[date_col].dt.to_period('M')
    monthly_counts = df_temp.groupby('year_month').size().reset_index(name='count')
    monthly_counts['year_month'] = monthly_counts['year_month'].astype(str)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    ax.plot(monthly_counts['year_month'], monthly_counts['count'], 
           marker='o', linewidth=2, markersize=6, color=config.COLOR_PALETTE['primary'])
    
    ax.set_xlabel('Mes')
    ax.set_ylabel('Número de Casos')
    ax.set_title('Distribución Temporal de Casos')
    ax.grid(True, alpha=0.3)
    
    # Rotar etiquetas si hay muchas
    if len(monthly_counts) > 12:
        plt.xticks(rotation=45, ha='right')
        # Mostrar solo algunas etiquetas
        step = max(1, len(monthly_counts) // 12)
        ax.set_xticks(range(0, len(monthly_counts), step))
        ax.set_xticklabels(monthly_counts['year_month'][::step])
    else:
        plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    
    return fig

def create_interactive_scatter_pca(pca_df, target_col, class_names):
    """
    Crea gráfico interactivo de PCA con Plotly.
    
    Args:
        pca_df: DataFrame con componentes PCA y target
        target_col: Columna objetivo
        class_names: Nombres de clases
    
    Returns:
        Figura de Plotly
    """
    fig = px.scatter(
        pca_df, 
        x='PC1', 
        y='PC2',
        color=target_col,
        color_discrete_map=config.DISEASE_COLORS,
        title='Análisis de Componentes Principales (PCA)',
        labels={'PC1': 'Componente Principal 1', 'PC2': 'Componente Principal 2'},
        hover_data=[target_col]
    )
    
    fig.update_traces(marker=dict(size=6, opacity=0.7))
    fig.update_layout(
        width=900,
        height=600,
        legend_title_text='Diagnóstico'
    )
    
    return fig

def create_interactive_violin_plot(df, biomarker, target_col):
    """
    Crea gráfico de violín interactivo con Plotly.
    
    Args:
        df: DataFrame
        biomarker: Nombre del biomarcador
        target_col: Columna objetivo
    
    Returns:
        Figura de Plotly
    """
    fig = px.violin(
        df,
        x=target_col,
        y=biomarker,
        color=target_col,
        color_discrete_map=config.DISEASE_COLORS,
        box=True,
        title=f'Distribución de {biomarker} por Diagnóstico'
    )
    
    fig.update_layout(
        xaxis_title='Diagnóstico',
        yaxis_title=biomarker,
        showlegend=False,
        width=1000,
        height=600
    )
    
    return fig
