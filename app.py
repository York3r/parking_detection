import streamlit as st
import cv2
import numpy as np
import os
import json
from datetime import datetime
import pandas as pd
import io
import openpyxl
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter

# Импортируем детектор
from detector_side import SideViewParkingDetector

st.set_page_config(
    page_title="Анализ загруженности парковки ТЦ",
    layout="wide"
)

# Заголовок
st.title("🅿️ Анализ загруженности парковки ТЦ")

# Сайдбар с настройки
with st.sidebar:
    st.header("Настройки")

    # Настройки парковки
    total_spots = st.number_input(
        "Всего мест на парковке:",
        min_value=0,
        value=0,
        step=1,
        help="Укажите общее количество мест. Если неизвестно, оставьте 0."
    )

    # Параметры детекции
    confidence = st.slider(
        "Порог уверенности детекции",
        min_value=0.1,
        max_value=0.9,
        value=0.3,
        step=0.05,
        help="Чем ниже значение, тем больше объектов будет обнаружено"
    )


# Инициализация детектора
@st.cache_resource
def load_detector():
    return SideViewParkingDetector()


detector = load_detector()

# Основной интерфейс
tab1, tab2 = st.tabs(["📷 Анализ изображения", "📊 История"])

with tab1:
    # Загрузка изображения
    uploaded_file = st.file_uploader(
        "Загрузите изображение парковки",
        type=['jpg', 'png', 'jpeg']
    )

    if uploaded_file is not None:
        # Конвертируем изображение
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)

        if image is not None:
            # Показываем оригинал
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Оригинальное изображение")
                st.image(image, channels="BGR", use_column_width=True)

            with col2:
                st.subheader("Результат анализа")

                # Используем session_state для хранения результата
                if 'analysis_result' not in st.session_state:
                    st.session_state.analysis_result = None

                # Показываем результат ЕСЛИ ОН ЕСТЬ (сверху)
                if st.session_state.analysis_result and st.session_state.analysis_result.get(
                        'filename') == uploaded_file.name:
                    result = st.session_state.analysis_result

                    # 1. Картинка с детекцией (САМОЕ ВЕРХ)
                    st.image(result['result_image'], channels="BGR", use_column_width=True,
                             caption="Результат детекции")

                    # 2. Статистика
                    st.metric("Обнаружено транспортных средств", result['count'])

                    if result['count'] > 0:
                        # Расчет загруженности
                        if result['total_spots'] > 0:
                            occupied = min(result['count'], result['total_spots'])
                            free = max(0, result['total_spots'] - result['count'])
                            occupancy = (occupied / result['total_spots']) * 100

                            st.subheader("Загруженность парковки")

                            col_a, col_b, col_c = st.columns(3)
                            with col_a:
                                st.metric("Занято мест", occupied)
                            with col_b:
                                st.metric("Свободно мест", free)
                            with col_c:
                                st.metric("Загруженность", f"{occupancy:.1f}%")

                            st.progress(occupancy / 100)

                            # Статус
                            if occupancy < 30:
                                st.success("🟢 Свободно")
                            elif occupancy < 70:
                                st.info("🟡 Средняя загруженность")
                            else:
                                st.warning("🔴 Переполнена")
                        else:
                            st.info("Для расчета загруженности укажите общее количество мест в настройках")

                # 3. КНОПКА АНАЛИЗА (ПОСЛЕДНЯЯ, В САМОМ НИЗУ)
                if st.button("Запустить анализ", type="primary"):
                    # Сохраняем временный файл
                    os.makedirs("data/temp", exist_ok=True)
                    temp_path = f"data/temp/{uploaded_file.name}"
                    cv2.imwrite(temp_path, image)

                    # Запускаем детекцию
                    with st.spinner("Ищем транспортные средства..."):
                        try:
                            count, result_image, vehicles_info = detector.detect_vehicles(
                                temp_path,
                                confidence=confidence
                            )

                            # Сохраняем результат
                            st.session_state.analysis_result = {
                                'filename': uploaded_file.name,
                                'count': count,
                                'result_image': result_image,
                                'vehicles_info': vehicles_info,
                                'total_spots': total_spots
                            }

                            # Сохранение в историю
                            if count > 0:
                                occupied = min(count, total_spots) if total_spots > 0 else count
                                free = max(0, total_spots - count) if total_spots > 0 else 0
                                occupancy = (occupied / total_spots * 100) if total_spots > 0 else 0

                                history_entry = {
                                    'timestamp': datetime.now().isoformat(),
                                    'filename': uploaded_file.name,
                                    'vehicle_count': count,
                                    'total_spots': total_spots,
                                    'occupied_spots': occupied,
                                    'free_spots': free,
                                    'occupancy_rate': occupancy
                                }

                                os.makedirs("results", exist_ok=True)
                                try:
                                    with open('results/history.json', 'r', encoding='utf-8') as f:
                                        history = json.load(f)
                                except:
                                    history = []

                                history.append(history_entry)

                                with open('results/history.json', 'w', encoding='utf-8') as f:
                                    json.dump(history, f, indent=2, ensure_ascii=False)

                                st.success("✅ Результат сохранен в историю")

                            # Перезагружаем страницу чтобы показать результат
                            st.experimental_rerun()

                        except Exception as e:
                            st.error(f"Ошибка при анализе: {str(e)}")

                # Если еще не анализировали, показываем сообщение
                elif not st.session_state.analysis_result or st.session_state.analysis_result.get(
                        'filename') != uploaded_file.name:
                    st.info("Нажмите кнопку 'Запустить анализ' для обработки изображения")

with tab2:
    st.subheader("История анализов")

    try:
        with open('results/history.json', 'r', encoding='utf-8') as f:
            history = json.load(f)

        if history:
            # Создаем DataFrame для отображения
            df_data = []
            for entry in history:
                dt = datetime.fromisoformat(entry['timestamp'])

                # Форматируем данные
                row = {
                    'Дата': dt.strftime('%d.%m.%Y %H:%M'),
                    'Файл': entry['filename'],
                    'Машин': entry['vehicle_count']
                }

                # Добавляем данные о загруженности если они есть
                if entry['total_spots'] > 0:
                    row['Всего мест'] = int(entry['total_spots'])
                    row['Занято'] = entry['occupied_spots']
                    row['Свободно'] = entry['free_spots']
                    row['Загруженность'] = f"{entry['occupancy_rate']:.1f}%"
                else:
                    row['Всего мест'] = 0
                    row['Занято'] = entry['vehicle_count']
                    row['Свободно'] = 0
                    row['Загруженность'] = "0.0%"

                df_data.append(row)

            df = pd.DataFrame(df_data)
            st.dataframe(df, use_container_width=True)

            # ГРАФИК ЗАГРУЖЕННОСТИ
            # Проверяем есть ли данные для графика (где загруженность не 0.0%)
            if (df['Загруженность'] != '0.0%').any():
                st.subheader("📈 Динамика загруженности")

                # Создаем данные для графика
                chart_data = []
                for entry in history:
                    if entry['total_spots'] > 0:  # Только записи с данными о загруженности
                        dt = datetime.fromisoformat(entry['timestamp'])
                        chart_data.append({
                            'Время': dt,
                            'Загруженность %': entry['occupancy_rate']
                        })

                if chart_data:
                    # Создаем DataFrame для графика
                    chart_df = pd.DataFrame(chart_data)
                    chart_df = chart_df.set_index('Время')

                    # Сортируем по времени
                    chart_df = chart_df.sort_index()

                    # Показываем график
                    st.line_chart(chart_df['Загруженность %'])
            else:
                st.info("Для построения графика загруженности добавьте записи с указанием количества мест")

            # Кнопка экспорта в Excel С ФОРМАТИРОВАНИЕМ
            if len(df) > 0:
                excel_buffer = io.BytesIO()

                with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                    # Записываем данные
                    df.to_excel(writer, index=False, sheet_name='История анализов')

                    # Получаем workbook и worksheet для форматирования
                    workbook = writer.book
                    worksheet = writer.sheets['История анализов']

                    # Устанавливаем ширину столбцов
                    column_widths = {
                        'A': 18,  # Дата
                        'B': 30,  # Файл
                        'C': 12,  # Машин
                        'D': 12,  # Всего мест
                        'E': 12,  # Занято
                        'F': 12,  # Свободно
                        'G': 15  # Загруженность
                    }

                    for col, width in column_widths.items():
                        worksheet.column_dimensions[col].width = width

                    # Жирный шрифт для заголовков
                    for cell in worksheet[1]:
                        cell.font = Font(bold=True)
                        cell.alignment = Alignment(horizontal='center', vertical='center')

                    # Выравнивание данных
                    for row in worksheet.iter_rows(min_row=2, max_row=worksheet.max_row):
                        for cell in row:
                            if cell.column_letter in ['C', 'D', 'E', 'F']:  # Числовые столбцы
                                cell.alignment = Alignment(horizontal='center')
                            elif cell.column_letter == 'G':  # Проценты
                                cell.alignment = Alignment(horizontal='right')

                excel_buffer.seek(0)

                st.download_button(
                    label="📊 Скачать Excel отчет",
                    data=excel_buffer,
                    file_name=f"parking_history_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

        else:
            st.info("История анализов пуста")

    except FileNotFoundError:
        st.info("История анализов пока пуста")

# Футер
st.markdown("---")
st.caption("Система анализа загруженности парковки ТЦ | YOLOv8 | Streamlit")