# detector_side.py - УЛУЧШЕННАЯ версия для вида сбоку
import cv2
from ultralytics import YOLO
import numpy as np


class SideViewParkingDetector:
    def __init__(self):
        # Загружаем модель YOLOv8 - 's' лучше чем 'n' (больше точность)
        self.model = YOLO('yolov8s.pt')  # 's' - small, лучше чем 'nano'
        self.vehicle_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck
        print("✅ Детектор для вида сбоку загружен")

    def detect_vehicles(self, image_path, confidence=0.25):
        """
        Оптимизированная детекция для вида сбоку
        confidence: порог уверенности (понижаем для дальних машин)
        """
        print(f"\n🔍 Анализируем: {image_path}")

        # Загружаем изображение
        image = cv2.imread(image_path)
        if image is None:
            print("❌ Ошибка загрузки изображения")
            return 0, image

        print(f"📏 Размер изображения: {image.shape[1]}x{image.shape[0]} пикселей")

        # Запускаем детекцию с настройками
        results = self.model(image,
                             conf=confidence,  # порог уверенности
                             iou=0.45,  # порог пересечения
                             imgsz=640)  # размер для обработки

        vehicle_count = 0
        vehicles_info = []

        # Обрабатываем результаты
        if len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                class_id = int(box.cls)
                confidence = float(box.conf)

                if class_id in self.vehicle_classes:
                    vehicle_count += 1
                    class_name = self.model.names[class_id]
                    vehicles_info.append({
                        'class': class_name,
                        'confidence': confidence,
                        'bbox': box.xyxy[0].tolist()
                    })

                    print(f"   🚗 {class_name}: уверенность {confidence:.2f}")

        print(f"\n📊 Итого найдено: {vehicle_count} транспортных средств")

        # Рисуем результат
        if len(results) > 0:
            # Используем встроенную визуализацию YOLO
            result_image = results[0].plot(line_width=2, font_size=0.7)

            # Добавляем свою статистику на изображение
            h, w = result_image.shape[:2]
            text = f"Vehicles: {vehicle_count}"
            cv2.putText(result_image, text, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        else:
            result_image = image

        return vehicle_count, result_image, vehicles_info

    def get_detection_stats(self, vehicles_info):
        """Возвращает статистику по обнаруженным объектам"""
        if not vehicles_info:
            return {}

        stats = {
            'total': len(vehicles_info),
            'cars': sum(1 for v in vehicles_info if v['class'] == 'car'),
            'trucks': sum(1 for v in vehicles_info if v['class'] == 'truck'),
            'buses': sum(1 for v in vehicles_info if v['class'] == 'bus'),
            'motorcycles': sum(1 for v in vehicles_info if v['class'] == 'motorcycle'),
            'avg_confidence': np.mean([v['confidence'] for v in vehicles_info]) if vehicles_info else 0
        }

        return stats


# Тестирование
if __name__ == "__main__":
    detector = SideViewParkingDetector()

    # Тестовые изображения
    test_images = [
        "data/Screenshot_704.jpg",
        "data/test_parking.jpg",
        "data/parking_side.jpg"
    ]

    for img_path in test_images:
        import os

        if os.path.exists(img_path):
            print(f"\n{'=' * 50}")
            print(f"Тестируем: {img_path}")

            count, result_img, info = detector.detect_vehicles(img_path, confidence=0.2)

            if count > 0:
                stats = detector.get_detection_stats(info)
                print(f"\n📈 Статистика:")
                for key, value in stats.items():
                    print(f"   {key}: {value}")

                # Сохраняем результат
                os.makedirs("results", exist_ok=True)
                filename = os.path.basename(img_path)
                output_path = f"results/side_detection_{filename}"
                cv2.imwrite(output_path, result_img)
                print(f"💾 Результат сохранен: {output_path}")
            else:
                print("⚠️ Не найдено транспортных средств")
                print("   Попробуйте: увеличить контраст, изменить угол съемки")