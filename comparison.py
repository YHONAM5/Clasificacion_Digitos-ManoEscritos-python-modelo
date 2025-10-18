"""
KNN vs SVM vs CNN
"""
import tensorflow as tf
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import time

def compare_algorithms():
    print("Cargando datos para comparacion...")

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train_flat = x_train.reshape(x_train.shape[0], -1)
    x_test_flat = x_test.reshape(x_test.shape[0], -1)
    
    # Normalizar
    x_train_flat = x_train_flat.astype('float32') / 255.0
    x_test_flat = x_test_flat.astype('float32') / 255.0

    sample_size = 5000
    x_train_sample = x_train_flat[:sample_size]
    y_train_sample = y_train[:sample_size]
    x_test_sample = x_test_flat[:1000]
    y_test_sample = y_test[:1000]
    
    algoritmos = {
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=3),
        'Support Vector Machine': SVC(kernel='rbf', gamma='scale')
    }
    
    results = {}
    
    for name, model in algoritmos.items():
        print(f"\nEntrenando {name}...")
        start_time = time.time()
        
        model.fit(x_train_sample, y_train_sample)
        y_pred = model.predict(x_test_sample)
        accuracy = accuracy_score(y_test_sample, y_pred)
        
        training_time = time.time() - start_time
        results[name] = {'accuracy': accuracy, 'time': training_time}
        
        print(f"{name}: Precision = {accuracy:.4f}, Tiempo = {training_time:.2f}s")

    print("\n" + "==================================================")
    print("COMPARACION DE ALGORITMOS")
    print("==================================================")
    
    for name, result in results.items():
        print(f"Modelo: {name}:")
        print(f"    Precisión: {result['accuracy']:.4f}")
        print(f"    Tiempo entrenamiento: {result['time']:.2f}s")
        print()
compare_algorithms()