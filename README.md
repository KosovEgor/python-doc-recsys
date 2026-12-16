# Поиск по документации Python

Поиск по англоязычной документации Python, NumPy, pandas, scikit-learn и PyTorch. По запросу система возвращает фрагменты страниц с заголовками и ссылками на оригинал.

В корпусе 8 859 страниц и 148 962 фрагмента. Финальный каскад объединяет по 100 кандидатов от оптимизированного BM25 и IVF Flat 1024/32 через RRF с `c=10`. Cross-Encoder пересортировывает первые 20 результатов.

[Эксперименты](EXPERIMENTS.md) · [Golden Set](data/golden_set/README.md) · [Задание курса](https://levshaazz.github.io/deep-learning-for-search-summer-2026/ru/assignments/project-search/)

## Запуск

Нужны Python 3.12 и Git. При первой сборке нужен доступ к сайтам документации, GitHub и Hugging Face. Выполните из корня репозитория.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
HF_HUB_OFFLINE=1 python -m streamlit run app.py --browser.gatherUsageStats false
```

`python reproduce.py` собирает корпус и индексы и считает итоговые метрики. При повторном запуске скрипт переиспользует совместимые данные. На Apple M5 сборка с пустым каталогом данных и заранее загруженными моделями заняла 13 мин 22 с.

## Демо

Откройте [localhost:8501](http://localhost:8501) и введите запрос на английском, например `how to train decision tree sklearn`. В режиме **Final** используется каскад из [final_config.json](data/evaluation/final_config.json). Выберите **BM25 original**, чтобы сравнить выдачу по тому же запросу. Заголовки ведут на страницы документации, полный текст фрагмента доступен через **Show more**.

Если при сборке указали `--data-dir`, задайте тот же каталог в переменной `SEARCH_DATA_DIR` перед запуском демо. Для [ноутбука BM25](notebooks/bm25.ipynb) запустите `python -m notebook` и выполните ячейки до построения индекса включительно. Если корпусов несколько, задайте `CORPUS_PATH = "data/corpus/html_headers_192_32_5f65f818cd86a653/corpus.jsonl"`.

## Оценка

`python reproduce.py` оценивает шесть систем на 60 test-запросах Golden Set 2.3.0 с seed `20260605`. Параметры финального каскада выбраны на validation.

Для проверки с нуля укажите пустой каталог.

```bash
python reproduce.py --data-dir "$(mktemp -d)"
```

На macOS arm64 по умолчанию используется [эталон macOS](data/evaluation/macos/final_test_summary.csv), проверенный на Apple M5 с NumPy и Accelerate. На остальных платформах по умолчанию выбран [исходный прогон](data/evaluation/final_test_summary.csv), на Mac его можно выбрать через `--reference published`. Совпадение выдачи при чистой сборке зависит от окружения.

Таблица `final_test_metrics.csv`, ранжирования и парный тест сохраняются в `data/corpus/final_test_macos/` или `data/corpus/final_test/`. С `--data-dir` эти каталоги создаются под `<data-dir>/corpus/`. [Формулы](EXPERIMENTS.md#формулы) · [Итоговая оценка и абляции](EXPERIMENTS.md#оценка-на-60-отложенных-запросах) · [Воспроизводимость](EXPERIMENTS.md#эталон-macos)

## Структура проекта

| Каталог | Содержимое |
| --- | --- |
| [parsers](parsers/) | Скачивание HTML и извлечение текста со структурой страниц |
| [chunking](chunking/) | Разбиение страниц на чанки и добавление заголовков |
| [retrieval](retrieval/) | BM25, Dense, IVF Flat, гибридный поиск, Cross-Encoder и вывод результатов |
| [evaluation](evaluation/) | Метрики ранжирования и покрытие исходных фрагментов |
| [data/golden_set](data/golden_set/) | Запросы, разметка и версии документации |
| [notebooks](notebooks/) | [Сравнение разбиений](notebooks/inspect_corpus.ipynb), [оценка baseline](notebooks/evaluation.ipynb) и [подбор параметров](notebooks/bm25_experiments.ipynb) |

При сборке HTML сохраняется в `data/raw/`, разобранные страницы в `data/parsed/`, корпуса в `data/corpus/`. Эти данные не входят в репозиторий.
