# Detección de glaucoma con redes neuronales sobre datos clínicos

![Python](https://img.shields.io/badge/Python-3-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange) ![Optuna](https://img.shields.io/badge/Optuna-HPO-6f42c1) ![SMOTE](https://img.shields.io/badge/imbalanced--learn-SMOTE-green)

> **EN:** Neural network for glaucoma screening from 28 clinical optic-nerve features on an imbalanced dataset (26 % positives). Stratified 10-fold CV, SMOTE (sensitivity 0.03 → 0.57), Optuna tuning of Adam / SGD-Nesterov / AdamW (sensitivity 0.70) and ReliefF feature selection (28 → 7 features).

Proyecto del curso **Sistemas Inteligentes** (Ingeniería de Sistemas). En un problema médico, la **sensibilidad** (no dejar pasar casos positivos) importa más que la accuracy, así que todo el trabajo se orienta a esa métrica.

## Problema
Clasificar registros como glaucoma positivo o negativo a partir de variables derivadas del análisis del nervio óptico: áreas y diámetros de copa y disco, relaciones copa/disco, regla I/S, entre otras.

## Pipeline
1. **Preparación y análisis exploratorio**
   - 652 registros y 32 columnas; se eliminaron 2 registros sin etiqueta → 650.
   - 28 variables de entrada; se excluyó el identificador de archivo y se analizó si `Tipo_Ojo` aportaba información.
   - Codificación binaria de la clase, división estratificada 70/15/15 y estandarización ajustada solo con Train.
2. **Red neuronal inicial** con Early Stopping y **Stratified 10-Fold Cross Validation**.
   - Accuracy media de 0.733, pero sensibilidad de solo 0.03: el modelo predecía casi todo como negativo. Se analizó con matrices de confusión, classification report y curvas ROC.
3. **Tratamiento del desbalance con SMOTE**, aplicado solo dentro de Train de cada fold para evitar fuga de información.
   - Sensibilidad en Validation: **0.03 → 0.57**.
4. **Optimización de hiperparámetros con Optuna** (neuronas, activación, dropout, learning rate, batch size), evaluando cada configuración con 10-fold CV.

   | Optimizador | Sensibilidad media (Validation) |
   |---|---:|
   | **Adam** | **0.700 ± 0.051** |
   | SGD con Nesterov | 0.696 ± 0.051 |
   | AdamW | 0.684 |

5. **Reducción de dimensionalidad con ReliefF**: ranking de importancia y punto de codo → 7 variables (`cumplimiento`, `Area_Copa`, `DiametroX_Disco`, `DiametroX_Copa`, `Area_Disco`, `I/S`, `RimDiscAreaRatio`).
   - 150 corridas con el conjunto reducido. Adam pasó de 0.70 a 0.64 de sensibilidad media: con 4 veces menos variables se conserva gran parte del rendimiento.
   - Las mejores corridas detectaron 22 de 25 casos positivos (sensibilidad 0.88), con ROC-AUC de hasta 0.80 en Validation.

## Lo que demuestra este proyecto
- Por qué la accuracy engaña en datos desbalanceados, y cómo corregirlo.
- Validación cruzada sin fuga de información (escalado y SMOTE ajustados dentro de cada fold).
- Búsqueda de hiperparámetros con Optuna en lugar de Grid Search.
- Selección de características y análisis del costo de reducir dimensionalidad.

## Tecnologías
Python · TensorFlow/Keras · scikit-learn · Optuna · imbalanced-learn (SMOTE) · skrebate (ReliefF) · pandas · NumPy · Matplotlib · Google Colab

## Cómo ejecutarlo
1. Abre el notebook en Google Colab (`Archivo → Abrir notebook → GitHub`).
2. Los datos fueron entregados por el curso y **no se incluyen** en el repositorio. Ajusta la ruta del archivo en la primera sección.
3. Instala las dependencias que no trae Colab: `pip install imbalanced-learn skrebate optuna`.

## Autora
**María Sofía Oyola Lozano** · [LinkedIn](https://www.linkedin.com/in/maria-sofia-oyola-lozano) · [GitHub](https://github.com/SofiOyola)
