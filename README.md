# REST API для детекции логотипа Т-Банка

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

### Обзор проекта

Этот проект представляет собой **REST API-сервис**, созданный для обнаружения логотипа Т-Банка на изображениях. Сервис реализован на **FastAPI**, а для детекции используется обученная модель **YOLOv8**. Всё решение упаковано в **Docker-контейнер**, что позволяет запустить его одной командой и гарантирует стабильную работу на любой платформе.

---

### Инструкции по запуску

Для запуска сервиса вам потребуется установленный **Docker**.

1.  **Скачайте веса модели.**
    Веса обученной модели (`best.pt`) доступны по ссылке:
    [**ТУТ**](https://drive.google.com/file/d/1jAlyyt8_2ocwTmgEhZhY0NZJCWnw8OXt/view?usp=sharing)

2.  **Подготовьте проект.**
    Создайте папку `checkpoints` в корневом каталоге проекта и поместите туда файл `best.pt`. Убедитесь, что у вас есть все файлы, как показано в структуре ниже:
    ```
    /ваш_проект/
    ├── app/
    │   └── main.py
    ├── checkpoints/
    │   └── best.pt
    ├── Dockerfile
    ├── README.md
    └── requirements.txt
    ```

3.  **Соберите Docker-образ.**
    Откройте терминал в корневой папке проекта и выполните команду:
    ```bash
    docker build -t tbank_detector .
    ```

4.  **Запустите Docker-контейнер.**
    ```bash
    docker run -p 8000:8000 tbank_detector
    ```

Сервис будет запущен и доступен по адресу **`http://localhost:8000`**.

---

### Контракт API

Сервис предоставляет один основной эндпоинт, который соответствует контракту из задания.

#### `/detect`

* **Метод:** `POST`
* **Описание:** Детекция логотипа Т-Банка на загруженном изображении.
* **Тело запроса:** `file` (файл изображения в формате JPEG, PNG, BMP или WEBP).
* **Ответ (успех):**
    ```json
    {
      "detections": [
        {
          "bbox": {
            "x_min": 150,
            "y_min": 200,
            "x_max": 250,
            "y_max": 300
          }
        }
      ]
    }
    ```
* **Ответ (ошибка):**
    ```json
    {
      "error": "Описание ошибки",
      "detail": "Дополнительная информация"
    }
    ```

### Мой путь к решению

> *Я узнал о контесте 17 сентября, поэтому мое решение можно расценить как сделанное на коленке:D Но, несмотря на страхи перед такой большо задачей и боли в голове постарался выжать максимум от оставшегося времени и вместе с этим я всё равно получил удовольствие от процесса!*

#### 1. Подготовка данных: боль и просветление

Процесс подготовки и разметки данных оказался самым трудоёмким. После него все остальные пункты решились буквально за час. 

Сперва я попробовал отфильтровать изображения с помощью [**CLIP**](https://github.com/openai/CLIP) , используя большое количество позитивных и негативных промптов. У меня не было времени выстраивать сложную логику, поэтому я выбрал самый базовый подход (`max_iou_max`) и поставил высокий порог. 
Однако всё равно оставался "мусор", и я быстро пробежался по нему вручную. Заодно столкнулся с проблемами несовместимости версий библиотек Python.

## Промпты для CLIP
```python
positive_prompts = [

# Подробное описание по форме, символу и цвету

"a symmetrical logo of a black T letter inside a bright yellow shield",

"a clean, crisp logo of a black T-shaped symbol on a white shield",

"a minimalist logo of a single black T letter",

"a logo of a single black T-shaped symbol",

# Контекст и расположение

"a photo of a logo with a black T on a yellow shield on a building",

"a logo on a credit card, a black T-shaped symbol in a white shield",

"a photo of a logo with a black T letter on a yellow shield",

"a photo of a logo with a black T-shaped symbol on a white shield",

# Различные условия съемки

"a high-quality photo of a T-shaped symbol logo",

"a close-up of a T letter logo on a product",

"a clear photo of a T-shaped symbol logo in daylight",

# Использование более конкретных терминов

"a brand symbol of a black T letter inside a yellow crest",

"the emblem of a black T-shaped symbol on a white background"

]

```

```python
negative_prompts = [

# Исключения по форме, цвету и символам

"a logo with a long text or a wordmark",

"a logo that is not a shield shape",

"a round or square logo",

"a blue or green logo",

"a coat of arms that is not yellow or white",

"an asymmetrical logo",

"a logo with an abstract or complex symbol",

"a logo with a yellow shield but without a T-shaped symbol",

"a white shield with a symbol inside that is not a T-shaped symbol",

"a different logo that is a T-shaped symbol but not on a shield",

"a T-shaped symbol that is not a logo",

"a logo of a different bank or company",

  

# Исключения по объектам и сценам

"a photo of a car with a logo on it",

"a photo of a plane",

"a logo on a gas station",

"a photo of a person holding a credit card without a logo",

"a building with a different logo on it",

"an interior of a bank without a T-Bank logo",

"a photo of a product with a logo but no T-shaped symbol",

]
```

После того как я убрал все лишние изображения и оставил только содержащие логотип Т-Банка у меня осталось всего 83 файла. Я добавил еще около 40 изображений из интернета но этого все равно конечно недостаточно для точного обучения. Однако работаем с чем есть. 

Для разметки я решил использовать [**Label Studio**](https://labelstud.io/)  с [**SAM2**](https://github.com/facebookresearch/segment-anything) , но наткнулся на целый ряд ошибок. Чтобы не терять время на их решение, я использовал тот же [SAM2](https://github.com/facebookresearch/segment-anything) , но "методом тыка" в середину изображения находил логотип и сохранял данные в формате YOLO. Попытки довести разметку до идеала в Label Studio также не увенчались успехом из-за нового потка ошибок с несовпадением версий/форматов. С пониманием, что времени остается мало, а сдаваться не хочется, Я решил оставить разметку как есть и двигаться дальше.

#### 2. Тренировка модели

С этим пунктом всё было проще. Я разделил датасет на обучающую и валидационную выборки в соотношении 80/20. В качестве архитектуры для детекции я выбрал **YOLOv8n**  обеспечивает хороший баланс между точностью и скоростью, что важно в рамках заданных ограничений по мощности/времени.

#### 3. API-сервис

API-сервис был разработан на **FastAPI**. Весь сервис был упакован в Docker-контейнер, чтобы соответствовать требованиям конкурса и гарантировать, что он будет работать везде.

---

### Дополнительные размышления

#### Анализ проблем и альтернативы

* **Логика отбора:** Как я описал выше, после автоматического отбора осталось много “шума”. Важно доработать промпты для более точной оценки изображений и сделать более точную итоговую логику отсева кандидата. 
* **Качество разметки:** Отдельный пункт. Очевидно, что точность моей модели сильно зависит от качества разметки, которую я не смог довести до идеала. В будущем можно было бы использовать более надёжный и стабильный инструмент для разметки.
* **Оптимизация:** Модель YOLOv8n — отличный старт, но для более высокой производительности можно было бы попробовать более легковесные архитектуры, такие как YOLOv8n-c, или использовать квантование модели.

---

### Контакты

telegram: s2piid
email: vasilevskgeorge@gmail.com
