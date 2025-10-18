import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import seaborn as sns
import os

class DigitClassifier:
    def __init__(self):
        self.model = None
        self.history = None
        
    def load_data(self):
        print("Cargando el dataset MNIST...")
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

        # normalizamos y redimensionamos
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
        
        x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
        x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)
        
        #
        y_train = tf.keras.utils.to_categorical(y_train, 10)
        y_test = tf.keras.utils.to_categorical(y_test, 10)
        
        print(f"Datos cargados: {x_train.shape[0]} entrenamiento, {x_test.shape[0]} prueba")
        return (x_train, y_train), (x_test, y_test)
    
    def create_model(self):
        print("Creando el modelo de CNN...")
        self.model = models.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(10, activation='softmax')
        ])
        
        self.model.compile(optimizer='adam',loss='categorical_crossentropy', metrics=['accuracy'])
        
        self.model.summary()
        return self.model
    
    def train(self, x_train, y_train, x_val, y_val, epochs=10):

        print("entrenando nuestro modelo...")
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.2)
        ]
        
        self.history = self.model.fit(
            x_train, y_train,
            batch_size=128,
            epochs=epochs,
            validation_data=(x_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def evaluate(self, x_test, y_test):
        print("Evaluando nuestro modelo...")
        loss, accuracy = self.model.evaluate(x_test, y_test, verbose=0)
        
        # Predicciones
        y_predict = self.model.predict(x_test)
        y_predict_classes = np.argmax(y_predict, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)
        
        # Matriz de confusión
        cm = confusion_matrix(y_true_classes, y_predict_classes)
        
        # Reporte de clasificación
        report = classification_report(y_true_classes, y_predict_classes, output_dict=True)
        
        results = {
            'accuracy': accuracy,
            'loss': loss,
            'precision': report['macro avg']['precision'],
            'recall': report['macro avg']['recall'],
            'f1_score': report['macro avg']['f1-score'],
            'confusion_matrix': cm,
            'classification_report': report
        }
        
        self.print_metrics(results)
        self.plot_results(cm, self.history)
        
        return results
    
    def print_metrics(self, results):
        print("=========================================================")
        print("METRICAS DE EVALUACION FINAL")
        print("=========================================================")
        print(f"Precisión (Accuracy): {results['accuracy']:.4f}")
        print(f"Pérdida (Loss): {results['loss']:.4f}")
        print(f"Precisión (Precision): {results['precision']:.4f}")
        print(f"Recall: {results['recall']:.4f}")
        print(f"F1-Score: {results['f1_score']:.4f}")
        print("=========================================================")
    
    def plot_results(self, cm, history):
        # Generar graf
        os.makedirs('results', exist_ok=True)
        
        # Grafico One Matriz de confusion
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Matriz de Confusión')
        plt.ylabel('Real')
        plt.xlabel('Predicho')
        
        # Grafico Two Evolucion del entrenamiento
        plt.subplot(1, 2, 2)
        plt.plot(history.history['accuracy'], label='Precision Entrenamiento')
        plt.plot(history.history['val_accuracy'], label='Precision Validacion')
        plt.title('Evolucion del Entrenamiento')
        plt.ylabel('Precisión')
        plt.xlabel('Época')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('results/resultados_finales.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, filename='modelo_digitos.h5'):
        os.makedirs('models', exist_ok=True)
        self.model.save(f'models/{filename}')
        print(f"Modelo guardado en: models/{filename}")
    
    def predict_single(self, image):
        if self.model is None:
            raise ValueError("Modelo no entrenado. Ejecuta train() primero.")
        
        prediction = self.model.predict(image.reshape(1, 28, 28, 1))
        return np.argmax(prediction), np.max(prediction)

def main():
    print("=======================================================")
    print("SISTEMA DE CLASIFICACIÓN DE DIGITOS MANUSCRITOS")
    print("Empresa: TecnoForms - Solucion Automatizada")
    print("=======================================================")

    classifier = DigitClassifier()
    
    # 1. Cargar datos
    (x_train, y_train), (x_test, y_test) = classifier.load_data()
    
    # 2. Crear modelo
    classifier.create_model()
    
    # 3. Entrenar modelo
    classifier.train(x_train, y_train, x_test, y_test, epochs=15)
    
    # 4. Evaluar modelo
    results = classifier.evaluate(x_test, y_test)
    
    # 5. Guardar modelo
    classifier.save_model()
    
    print("\nPROCESO COMPLETADO EXITOSAMENTE")
    print("Resultados guardados en carpeta 'results/'")
    print("Modelo guardado en carpeta 'models/'")
main()