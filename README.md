# Поиск по документации Python

Поиск по англоязычной документации Python, NumPy, pandas, scikit-learn и PyTorch. По запросу система возвращает фрагменты страниц с заголовками и ссылками на оригинал.

В корпусе 8 859 страниц и 148 962 фрагмента. Финальный поиск объединяет BM25 и IVF Flat через RRF, затем Cross-Encoder пересортировывает первые 20 результатов.

[Демо BM25](notebooks/bm25.ipynb) · [Эксперименты](EXPERIMENTS.md) · [Golden Set](data/golden_set/README.md)

## Запуск

Выполните из корня репозитория в виртуальном окружении с Python 3.12.

```bash
python -m pip install -r requirements.txt
python -m parsers.download
python -m parsers.parse
python -m chunking.build --strategy html_headers --chunk-size 192 --overlap 32
python -m notebook
```

Чтобы построить `dense.zip`, откройте [ноутбук Dense Retrieval](notebooks/dense_retrieval.ipynb) и выполните разделы «Корпус» и «Эмбеддинги». При повторном запуске ноутбук загрузит готовый индекс. Для быстрой проверки BM25 на трёх страницах каждой библиотеки добавьте `--sample` к командам скачивания, парсинга и сборки и задайте `SAMPLE = True` в демо. Для оценки нужен полный корпус.

## Демо

1. Откройте [bm25.ipynb](notebooks/bm25.ipynb). По умолчанию ноутбук выбирает последний собранный корпус с нужной стратегией. Если корпусов несколько, для воспроизведения baseline задайте `CORPUS_PATH = "data/corpus/html_headers_192_32_5f65f818cd86a653/corpus.jsonl"`.
2. Выполните ячейки до построения индекса включительно. Для полного корпуса должно получиться 148 962 чанка.
3. В ячейке с `query` введите запрос на английском, например `how to train decision tree sklearn`. Для каждого следующего запроса достаточно повторить эту ячейку.

Чтобы проверить финальный поиск, выполните эту ячейку после раздела «Эмбеддинги» в [ноутбуке Dense Retrieval](notebooks/dense_retrieval.ipynb). Для следующего запроса достаточно повторить последнюю строку с новым текстом.

```python
from retrieval.bm25 import BM25
from retrieval.display import show_results
from retrieval.hybrid import HybridRetrieval
from retrieval.ivf import IVFRetrieval
from retrieval.reranker import CrossEncoderReranker

bm25 = BM25(tokenizer="combined", k1=1.2, b=0.5).fit(dense.chunks)
ivf = IVFRetrieval(dense, nlist=1024, nprobe=32, seed=20260605).fit()
hybrid = HybridRetrieval(bm25, ivf, depth=100, method="rrf", c=10)
search = CrossEncoderReranker(hybrid, rerank_depth=20, batch_size=32)

show_results(search.search("how to train decision tree sklearn", k=10))
```

## Оценка

На validation перебираем конфигурации, на test считаем метрики для настроек из [final_config.json](data/evaluation/final_config.json). Разметку test и аудит берём из репозитория.

```bash
corpus=data/corpus/html_headers_192_32_5f65f818cd86a653
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m evaluation.final_validation --index "$corpus/dense.zip"
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m evaluation.final_test run \
  --confirm-locked-test-config --index "$corpus/dense.zip"
python -m evaluation.final_test finalize \
  --corpus "$corpus/corpus.jsonl" \
  --qrels data/evaluation/final_test_judgments.jsonl \
  --audit data/evaluation/final_test_audit.jsonl
```

Результаты прогона сохраняются в `data/corpus/final_validation/` и `data/corpus/final_test/`. Сводные таблицы, абляции, парный тест и разбор ошибок находятся в [EXPERIMENTS.md](EXPERIMENTS.md).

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
