import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
import os


def create_test_images():
    # Crea imagenes de prueba del dataset MNIST
    print("Generando imagenes de prueba...")

    # Cargar datos
    (_, _), (x_test, y_test) = mnist.load_data()

    # Crear carpetas
    os.makedirs('test_images', exist_ok=True)

    # Guardar 10 imagenes de prueba
    for i in range(10):
        plt.figure(figsize=(2, 2))
        plt.imshow(x_test[i], cmap='gray')
        plt.axis('off')
        plt.savefig(f'test_images/digit_{y_test[i]}_{i:02d}.png',
                    bbox_inches='tight', pad_inches=0)
        plt.close()

    print("10 imagenes de prueba creadas en carpeta 'test_images/'")
    print("Puedes usar estas imágenes para probar el sistema de prediccion Gracias..")


def create_custom_digits():
    os.makedirs('custom_digits', exist_ok=True)

    # Ejemplo: crear un 7 simple
    digit_7 = np.zeros((28, 28))
    digit_7[5:8, 10:18] = 255  # Línea horizontal superior
    digit_7[8:23, 15:18] = 255  # Línea vertical derecha
    digit_7[21:24, 8:15] = 255  # Línea horizontal inferior

    plt.imsave('custom_digits/digit_7_custom.png', digit_7, cmap='gray')
    print("Dígito personalizado creado: custom_digits/digit_7_custom.png")



create_test_images()
create_custom_digits()