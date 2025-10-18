# Sistema de Clasificación de Dígitos Manuscritos

## Descripción
Solución de Machine Learning para la empresa **TecnoForms** que automatiza la clasificación de dígitos manuscritos en formularios físicos.

##  Objetivo
Desarrollar un sistema preciso que identifique dígitos manuscritos (0-9) usando Redes Neuronales Convolucionales.

##  Tecnologías Utilizadas
- TensorFlow/Keras
- Scikit-learn
- Matplotlib
- NumPy
- pandas
- Seaborn
- opencv-python
- pillow

## Estructura de Archivos
```
 proyecto_digitos/
  │
  ├── main.py ==> Archivo principal (ejecutar este)
  ├── comparison.py ==>  Comparación de algoritmos
  ├── predict.py ==> 
  ├── utils.py ==> 🔧 Funciones utilitarias
  ├── requirements.txt ==> 📦 Dependencias
  └── README.md ==>  Documentación
```

##  Instalación y Ejecución

### Paso 0: Entorno/Ambiente Virtual (opcional)
```bash
    # (01) Crear Entorno virtual
    python -m venv <entorno_virtual (.venv)>
    
    # (02) Activar entono virtual
        source .venv/Scripts/activate
        source .venv/bin/activate
        .\.venv\Scripts\activate.bat
        .\.venv\Scripts\Activate.ps1
    
```

### Paso 1: Instalar dependencias
```bash
    pip install -r requirements.txt
```

### Paso 2: Ejecuta el sistema principal
```bash
    python main.py
```
> Resultado:
![Entrenamiento del modelo](assets/01_img.png)

### Paso 3: Comparar algoritmos (opcional)
```bash
    python comparison.py
```
> Resultado:
> ![Comparación de modelos](assets/02_img.png)

### Paso 4: Crear imágenes de prueba
```bash
    python create_test_images.py
```
> Resultado:

[//]: # (> ![Creamos imágenes de prueba]&#40;assets/03_img.png&#41;)
> 
> <img src="assets/03_img.png" alt="Captura del Modelo" width="200" height="200">

### Paso 5: Predicciones e interacción con el sistema
```bash
    python predict.py
```
> Resultado un MENU:
> ![Predicción e interacción](assets/04_img.png)
> 
> INTERACTUE CON EL SISTEMA:

[//]: # (> ![img.png]&#40;img.png&#41;)
> <img src="assets/05_img.png" alt="Captura del Modelo" width="300" height="300">

### Flujo del Sistema
* Carga de Datos: Dataset MNIST (70,000 imágenes 28x28 píxeles)

* Preprocesamiento: Normalización y redimensionamiento

* Modelado: Arquitectura CNN con 3 capas convolucionales

* Entrenamiento: 15 épocas con early stopping

* Evaluación: Métricas de precisión, recall, F1-score

* Resultados: Gráficos y matriz de confusión


### 🧠 Arquitectura del Modelo
> * Capa 1: Conv2D (32 filtros, 3x3) + MaxPooling
> * Capa 2: Conv2D (64 filtros, 3x3) + MaxPooling
> * Capa 3: Conv2D (64 filtros, 3x3)
> * Capa 4: Flatten + Dense (64 neuronas) + Dropout
> * Capa 5: Dense (10 neuronas, softmax)

### 📁 Resultados Generados
* results/resultados_finales.png: Gráficos combinados

* results/muestras_dataset.png: Ejemplos del dataset

* results/reporte_entrenamiento.txt: Métricas detalladas

* models/modelo_digitos.h5: Modelo entrenado

