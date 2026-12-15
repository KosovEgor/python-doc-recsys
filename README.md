# Поиск по документации Python

Поиск по англоязычной документации Python, NumPy, pandas, scikit-learn и PyTorch. По запросу система возвращает фрагменты страниц с заголовками и ссылками на оригинал.

В корпусе 8 859 страниц и 148 962 фрагмента. Финальный каскад объединяет по 100 кандидатов от оптимизированного BM25 и IVF Flat 1024/32 через RRF с `c=10`. Cross-Encoder пересортировывает первые 20 результатов.

[Демо BM25](notebooks/bm25.ipynb) · [Эксперименты](EXPERIMENTS.md) · [Golden Set](data/golden_set/README.md)

## Запуск

Выполните из корня репозитория в виртуальном окружении с Python 3.12.

```bash
python -m pip install -r requirements.txt
python reproduce.py
streamlit run app.py
```

При первом запуске нужны Git, доступ к сайтам документации, GitHub и Hugging Face. Скрипт проверяет контрольные суммы разобранных страниц и корпуса, собирает индексы BM25, Dense и IVF и переиспользует совместимые данные при повторном запуске. Новые индексы сохраняются в `reproduction/` внутри папки корпуса.

## Демо

Введите запрос на английском, например `how to train decision tree sklearn`. В режиме **Final** используется каскад из [final_config.json](data/evaluation/final_config.json). Выберите **BM25 original**, чтобы сравнить выдачу по тому же запросу. Заголовки ведут на страницы документации, полный текст фрагмента доступен через **Show more**.

После подготовки моделей и индексов демо можно запустить с `HF_HUB_OFFLINE=1 streamlit run app.py --browser.gatherUsageStats false`. Для индексов из другого каталога задайте `SEARCH_DATA_DIR` перед запуском.

Для демо в [ноутбуке BM25](notebooks/bm25.ipynb) запустите `python -m notebook` и выполните ячейки до построения индекса включительно. Если корпусов несколько, для воспроизведения baseline задайте `CORPUS_PATH = "data/corpus/html_headers_192_32_5f65f818cd86a653/corpus.jsonl"`.

## Оценка

На validation перебираем конфигурации, на test считаем метрики для настроек из [final_config.json](data/evaluation/final_config.json). Команда `python reproduce.py` прогоняет шесть систем на всех 60 test-запросах Golden Set 2.3.0 с seed `20260605`. Дополнительную разметку и аудит берём из репозитория.

На macOS arm64 команда по умолчанию использует [эталон macOS](data/evaluation/macos/final_test_summary.csv). Его проверили на Apple M5 с NumPy и Accelerate. Для исходного [опубликованного прогона](data/evaluation/final_test_summary.csv) используйте `python reproduce.py --reference published`. На других платформах этот режим выбран по умолчанию.

Для проверки с нуля укажите пустой каталог.

```bash
data_dir=$(mktemp -d)
python reproduce.py --data-dir "$data_dir"
```

Файлы эталона macOS сохраняются в `data/corpus/final_test_macos/`, исходного прогона — в `data/corpus/final_test/`. С `--data-dir` эти каталоги создаются под `<data-dir>/corpus/`. Итоговые метрики и парный тест записываются после проверки пула и аудита. В режиме macOS дополнительно сверяется контрольная сумма всех ранжирований.

| Файл | Содержимое |
| --- | --- |
| `final_test_metrics.csv` | Сводная таблица шести систем |
| `final_test_runs.jsonl` | ID чанков в top-100 для каждой системы и запроса |
| `final_test_pending.jsonl` | Пары из top-10, отсутствующие в основном файле qrels |
| `final_test_paired_test.jsonl` | Парный тест финального каскада против исходного BM25 |
| `final_test_run_manifest.jsonl`, `final_test_environment.json` | Контрольные суммы, состав пула, окружение и пути к индексам |

Для повторного подбора параметров запустите `python -m evaluation.final_validation --index "$dense_index"`, где `dense_index` — путь к индексу из `final_test_environment.json`. Сводные таблицы, абляции, парный тест и разбор ошибок находятся в [EXPERIMENTS.md](EXPERIMENTS.md).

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
