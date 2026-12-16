# search-ads-ranking

# Ранжирование объявлений в поиске (NDCG@10)

Решение задачи ранжирования объявлений внутри поисковой выдачи (`search_id`) по линейной метрике **NDCG@10** с весами действий `target ∈ {0, 1, 3}` (`1` — открытие карточки, `3` — контакт).

## Динамика результатов (Public Test)

| Версия | Ключевые изменения | Public Test NDCG@10 |
| :--- | :--- | :---: |
| **v1** | LightGBM (`LambdaRank` + `ExpectedGain`), базовый TF-IDF | `0.29184368` |
| **v2** | Char/Translit TF-IDF, BM25, LOO-центроид выдачи, сдвиг-инвариантная история, 5-Fold GroupKFold | `0.29704810` |
| **v3** | OOF Ridge по тексту, сущностные и дубликатные признаки (`query`, `title`, `item_id`), Inner-OOF TE, Residual Boosting, `CatBoost (YetiRank + Residual Cond)`, Stage-2 Reranker | `0.31528867` |
| **v4 (Final)** | Стеммированный `BM25`, калибровка `logit_offset` + `Weighted/Cond Residual`, `category × price_bin` TE, кросс-ранги (`pctr vs price/age`), ускоренный CatBoost | **`0.31561895`** |

## Валидация и анализ признаков

### Динамика улучшения качества по этапам
![Динамика улучшения качества по этапам](progress_stages.png)

### Топ-15 наиболее значимых признаков
![Топ-15 наиболее значимых признаков](feature_importance.png)

## Ключевые идеи решения

1. **Устранение сдвига распределений:** в тестовом периоде история просмотров заморожена до старта теста, поэтому абсолютные значения `user_*_hours_since_view` смещаются на `+24` часа каждый день. Они исключены и заменены на сдвиг-инвариантные разницы (`recency_item_vs_logcat` и отклонение от минимума внутри выдачи).
2. **Работа на 100% данных:** выдачи без действий (`max(target) == 0`) фильтруются только внутри listwise-ранкеров (`LambdaRank`, `Rank XENDCG`, `XGBRanker`, `YetiRank`). Для текстового `Ridge`, `Target Encoding` и вероятностных моделей используются все строки, что сохраняет калибровку на редких категориях, запросах и словах.
3. **Усиленный NLP-блок + OOF Ridge:** восстановление пропусков текста по `item_id`/`search_id`, словный `(1, 2)` и транслитерированный символьный `char_wb (3–5)` TF-IDF, обычный и стеммированный `BM25`, Leave-One-Out косинусная близость заголовка к центроиду выдачи, а также out-of-fold предсказания линейной модели `Ridge` по текстовой матрице.
4. **Конкурентный контекст и сущностные признаки:** внутрипоисковые `z-score`, ранги, кросс-ранги (`pctr` vs цена и возраст), `softmax(logit_pctr)`, энтропия `pctr`, разрывы до ближайших соседей, дубликаты заголовков внутри выдачи, статистики по `query` и `item_id` (включая факт снижения цены) и Inner-OOF Target Encoding без утечек (включая ценовые квантили `category × price_bin`).
5. **Ансамбль трёх семейств (5-Fold GroupKFold по `search_id`) + Stage-2:** сочетание listwise-ранкеров с линейным выигрышем и калиброванного Residual Boosting поверх `logit(pctr) + logit_offset` (LightGBM, XGBoost, CatBoost) + мета-ранкер второго уровня по контексту Топ-5 лидеров выдачи.

## Структура репозитория

- `solution.ipynb` — полный воспроизводимый ноутбук с обучением моделей, валидацией, графиками и генерацией прогнозов;
- `requirements.txt` — список необходимых библиотек;
- `progress_stages.png`, `feature_importance.png` — графики валидации и важности признаков.

## Инструкция по запуску

1. Клонируйте репозиторий или скачайте `solution.ipynb` и `requirements.txt`:
   ```bash
   git clone [https://github.com/ririkli/search-ads-ranking.git](https://github.com/ririkli/search-ads-ranking.git)
   cd search-ads-ranking
   ```
2. Установите зависимости:
   ```bash
   pip install -r requirements.txt
   ```
3. Поместите в директорию с ноутбуком файлы данных и скрипт упаковки из задания:
- train.csv.gz
- test.csv.gz
- sample_submission.csv
- pack_submission.py

4. Откройте solution.ipynb и запустите все ячейки последовательно (Run All).

5. После выполнения в директории появятся:
- submission.csv — полные прогнозы для всех пар (search_id, item_id) из теста
- submission-top10.txt — упакованный файл прогнозов.
