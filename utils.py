
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def visualize_dataset(x_train, y_train, num_samples=10):
    plt.figure(figsize=(12, 6))
    for i in range(num_samples):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_train[i].reshape(28, 28), cmap='gray')
        plt.title(f'Digito: {np.argmax(y_train[i])}')
        plt.axis('off')
    plt.tight_layout()
    plt.savefig('results/muestras_dataset.png', dpi=300, bbox_inches='tight')
    plt.show()

def data_augmentation(x_train, y_train):
    datagen = ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1
    )
    
    datagen.fit(x_train)
    return datagen

def save_training_report(results, filename='results/reporte_entrenamiento.txt'):
    with open(filename, 'w') as f:
        f.write("REPORTE DE ENTRENAMIENTO - CLASIFICADOR DE DÍGITOS\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Precisión Final: {results['accuracy']:.4f}\n")
        f.write(f"Pérdida Final: {results['loss']:.4f}\n")
        f.write(f"Precisión (Precision): {results['precision']:.4f}\n")
        f.write(f"Recall: {results['recall']:.4f}\n")
        f.write(f"F1-Score: {results['f1_score']:.4f}\n\n")
        
        f.write("MATRIZ DE CONFUSIÓN:\n")
        f.write(str(results['confusion_matrix']))
    
    print(f"Reporte guardado en: {filename}")

def load_trained_model(filename='models/modelo_digitos.h5'):
    return tf.keras.models.load_model(filename)