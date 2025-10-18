"""
Sistema de prediccion de digitos Manuscritos
carga el modelo entrenado y realiza la prediccion sobre nuevas imagenes
"""
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from PIL import Image


class DigitPredictor:
    def __init__(self, model_path='models/modelo_digitos.h5'):
        print("Inicializando Sistema de Prediccion...")
        try:
            self.model = tf.keras.models.load_model(model_path)
            print("Modelo cargado exitosamente...")
        except:
            print("Error: Primero entrena el modelo ejecutando (python main.py)")
            self.model = None

    def preprocess_image(self, image_path):
        # cargar img
        if isinstance(image_path, str):
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        else:
            image = image_path

        # redimensionar a 28x28 (tamaño MNIST)
        image = cv2.resize(image, (28, 28))

        if np.mean(image) > 127:
            image = 255 - image
        image = image.astype('float32') / 255.0
        image = image.reshape(1, 28, 28, 1)

        return image

    def predict_single(self, image_path):
        if self.model is None:
            return None, None

        processed_image = self.preprocess_image(image_path)

        prediction = self.model.predict(processed_image, verbose=0)
        predicted_digit = np.argmax(prediction)
        confidence = np.max(prediction)

        return predicted_digit, confidence

    def predict_multiple(self, images_folder):
        if self.model is None:
            return []

        results = []
        valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp')

        for filename in os.listdir(images_folder):
            if filename.lower().endswith(valid_extensions):
                image_path = os.path.join(images_folder, filename)
                digit, confidence = self.predict_single(image_path)

                results.append({
                    'image': filename,
                    'digit': digit,
                    'confidence': confidence,
                    'status': 'OK' if confidence > 0.7 else 'WARNING'
                })

        return results

    def draw_digit(self, width=200, height=200):
        print("\nModo Dibujo: Dibuja un dígito en la ventana...")
        print("Instrucciones:")
        print("   Dibuja un dígito (0-9) con el mouse")
        print("   Presiona (ESPACIO) para predecir")
        print("   Presiona (C) para limpiar")
        print("   Presiona (ESC) para salir")

        canvas = np.ones((height, width), dtype=np.uint8) * 255
        drawing = False

        def draw_circle(event, x, y, flags, param):
            nonlocal drawing

            if event == cv2.EVENT_LBUTTONDOWN:
                drawing = True
            elif event == cv2.EVENT_MOUSEMOVE:
                if drawing:
                    cv2.circle(canvas, (x, y), 10, 0, -1)
            elif event == cv2.EVENT_LBUTTONUP:
                drawing = False

        cv2.namedWindow('Dibuja un dígito')
        cv2.setMouseCallback('Dibuja un dígito', draw_circle)

        while True:
            cv2.imshow('Dibuja un dígito', canvas)
            key = cv2.waitKey(1) & 0xFF

            if key == 32:  # ESPACIO - Predecir
                digit, confidence = self.predict_single(canvas)
                print(f"\n==> Prediccion: {digit} (Pecision: {confidence:.2%})")

                # Mostrar resultado
                result_canvas = canvas.copy()
                cv2.putText(result_canvas, f'Predict: {digit} ({confidence:.1%})',
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
                cv2.imshow('Resultado', result_canvas)

            elif key == ord('c'):  # limpiar
                canvas = np.ones((height, width), dtype=np.uint8) * 255

            elif key == 27:  # ESC - salir
                break

        cv2.destroyAllWindows()


def main():
    print("=" * 60)
    print("SISTEMA DE PREDICCION DE DIGITOS MANUSCRITOS")
    print("=" * 60)

    predictor = DigitPredictor()

    if predictor.model is None:
        return

    while True:
        print("\nOPCIONES DE PREDICCIÓN:")
        print("1.  Predecir imagen individual")
        print("2.  Predecir múltiples imágenes")
        print("3.  Dibujar y predecir")
        print("4.  Salir")

        choice = input("\nSelecciona una opción (1-4): ").strip()

        if choice == "1":
            image_path = input("Ingresa la ruta de la imagen (=> test_images/digit_0_00.png): ").strip()
            if os.path.exists(image_path):
                digit, confidence = predictor.predict_single(image_path)
                print(f"\nRESULTADO:")
                print(f"   Digito: {digit}")
                print(f"   Precision: {confidence:.2%}")

                # Mostrar imagen
                img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                plt.imshow(img, cmap='gray')
                plt.title(f'Predicción: {digit} (Confianza: {confidence:.2%})')
                plt.axis('off')
                plt.show()
            else:
                print("ERROR La imagen no existe...")

        elif choice == '2':
            folder_path = input("Ingresa la ruta de la carpeta: ").strip()
            if os.path.exists(folder_path):
                results = predictor.predict_multiple(folder_path)

                if results:
                    print(f"\n RESULTADOS ({len(results)} imagenes):")
                    print("-" * 50)
                    for result in results:
                        print(
                            f"{result['status']} {result['image']}: Dígito {result['digit']} ({result['confidence']:.2%})")
                else:
                    print("No se encontraron imágenes validas:::")
            else:
                print("La carpeta no existe:::")

        elif choice == '3':
            predictor.draw_digit()

        elif choice == '4':
            print("Gracias por usar nuestro sistema:::::::::.....")
            break

        else:
            print("Opcion no valida")

main()