import cv2
import sys
import pandas
import argparse
import numpy as np


class VideoAnalyser:
    def __init__(self, video_path: str):
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            print("Ошибка: не удалось открыть видео файл!")
            sys.exit(1)

        # Получаем основные параметры видео
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.fps <= 0:
            self.fps = 30.0  # fallback, если fps не прочитался
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"Видео загружено: {self.width}x{self.height} @ {self.fps:.2f} fps")

        # Вычитание фона (упрощённая детекция движения/присутствия человека)
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            varThreshold=40,
            detectShadows=False
        )

        # ROI для одного выбранного столика (будет заполнен интерактивно)
        self.roi = None

        # Данные для аналитики
        self.events_df = pandas.DataFrame(columns=['timestamp_sec', 'event', 'state'])
        self.delays = []                    # список задержек (сек)
        self.prev_occupied = None
        self.last_departure_sec = None

        # Выбираем область столика на первом кадре
        self._select_table_roi()

        # Подготовка записи выходного видео
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.out = cv2.VideoWriter('output.mp4', fourcc, self.fps, (self.width, self.height))

    def _select_table_roi(self):
        """Интерактивный выбор столика с помощью cv2.selectROI"""
        ret, first_frame = self.cap.read()
        if not ret:
            print("Не удалось прочитать первый кадр для выбора ROI!")
            sys.exit(1)

        print("\n=== ВЫБЕРИТЕ ОБЛАСТЬ СТОЛИКА ===")
        print("1. Зажмите левую кнопку мыши и выделите прямоугольник вокруг столика")
        print("2. Нажмите ENTER или SPACE для подтверждения")
        print("3. Нажмите ESC, если нужно отменить и попробовать снова")

        self.roi = cv2.selectROI(
            "Выберите столик (drag + ENTER)", 
            first_frame, 
            fromCenter=False, 
            showCrosshair=True
        )
        cv2.destroyWindow("Выберите столик (drag + ENTER)")

        # Сбрасываем видео в начало
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        x, y, w, h = self.roi
        print(f"Выбран ROI стола: x={x}, y={y}, w={w}, h={h}\n")

    def _is_table_occupied(self, frame):
        """Определяет, есть ли человек в зоне столика (упрощённо через вычитание фона)"""
        x, y, w, h = self.roi
        if w <= 0 or h <= 0:
            return False

        roi_frame = frame[y:y+h, x:x+w]

        # Вычитание фона
        fgmask = self.subtractor.apply(roi_frame)

        # Морфология + порог для очистки шума
        _, thresh = cv2.threshold(fgmask, 150, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        clean_mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel)

        # Считаем площадь foreground
        foreground_area = cv2.countNonZero(clean_mask)
        roi_area = w * h

        # Порог — 3% площади столика (можно подкрутить под конкретное видео)
        return foreground_area > (roi_area * 0.03)

    def process_video(self):
        """Основной цикл обработки видео"""
        print("Запуск обработки видео... (нажмите 'q' в окне для досрочного завершения)")

        frame_count = 0

        while True:
            success, frame = self.cap.read()
            if not success:
                break

            frame_count += 1
            timestamp_sec = frame_count / self.fps

            # Детекция присутствия
            occupied = self._is_table_occupied(frame)
            current_state = "occupied" if occupied else "empty"

            # Логируем события только при смене состояния (или первый кадр)
            if self.prev_occupied is None:
                # Первый кадр — начальное состояние
                event = f"Начальное состояние: {'занят' if occupied else 'пустой'}"
                self.events_df.loc[len(self.events_df)] = [round(timestamp_sec, 2), event, current_state]
                self.prev_occupied = occupied

            elif occupied != self.prev_occupied:
                if occupied:
                    # Подход к столу после пустоты
                    event = "Подход к столу"
                    self.events_df.loc[len(self.events_df)] = [round(timestamp_sec, 2), event, current_state]

                    # Если был предыдущий уход — считаем задержку
                    if self.last_departure_sec is not None:
                        delay = timestamp_sec - self.last_departure_sec
                        self.delays.append(delay)
                        print(f"→ Задержка: {delay:.1f} сек (подход после ухода)")

                else:
                    # Стол стал пустым (гость ушёл)
                    event = "Стол пустой (гость ушёл)"
                    self.events_df.loc[len(self.events_df)] = [round(timestamp_sec, 2), event, current_state]
                    self.last_departure_sec = timestamp_sec

                self.prev_occupied = occupied

            # === ВИЗУАЛИЗАЦИЯ ===
            x, y, w, h = self.roi
            color = (0, 255, 0) if not occupied else (0, 0, 255)   # зелёный = пусто, красный = занят
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 4)

            # Текст состояния
            status_text = "ПУСТОЙ" if not occupied else "ЗАНЯТ"
            cv2.putText(frame, status_text, (x + 10, y - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)

            # Дополнительная информация в углу
            cv2.putText(frame, f"Кадр: {frame_count} | Время: {timestamp_sec:.1f}s",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Записываем кадр в выходное видео
            self.out.write(frame)

            # Показываем в реальном времени (для отладки)
            cv2.imshow('Table Cleaning Detector — Prototype', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Обработка прервана пользователем")
                break

        # === ЗАВЕРШЕНИЕ ===
        self.out.release()
        self.cap.release()
        cv2.destroyAllWindows()

        # Аналитика
        print("\n" + "="*60)
        print("ОБРАБОТКА ЗАВЕРШЕНА")
        print("="*60)

        if self.delays:
            avg_delay = sum(self.delays) / len(self.delays)
            print(f"Среднее время между уходом гостя и подходом следующего: {avg_delay:.1f} секунд")
            print(f"Всего зафиксировано подходов после ухода: {len(self.delays)}")
            
            # Сохраняем отчёт
            self.events_df.to_csv('events_log.csv', index=False)
            print("Отчёт событий сохранён в events_log.csv")
        else:
            print("Не удалось зафиксировать ни одной полной пары «уход → подход»")

        print(f"Результат видео: output.mp4 (с цветовой индикацией столика)")
        print(f"Выбранный столик: {self.roi}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Прототип системы детекции уборки столиков')
    parser.add_argument('--video', required=True, help='Путь к видео файлу (например: video1.mp4)')
    args = parser.parse_args()

    analyser = VideoAnalyser(args.video)
    analyser.process_video()