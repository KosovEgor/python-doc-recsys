# python-doc-recsys

Скачиваем документацию Python, NumPy, pandas, scikit-learn и PyTorch, парсим страницы и режем их на чанки.

Запуск из корня репозитория.

```bash
python -m pip install -r requirements.txt
python -m parsers.download --sample
python -m parsers.parse --sample
python -m chunking.build --sample --strategy html_headers
```

`--sample` берёт по три страницы на библиотеку. Для полного набора убери флаг из всех трёх команд.

HTML лежит в `data/raw/`, распарсенные страницы — в `data/parsed/`, готовые чанки — в `data/corpus/`. Чтобы попробовать `fixed`, `recursive`, `html` или `html_headers`, запусти только последнюю команду с нужным `--strategy`.

Сравнение на `DecisionTreeClassifier` есть в [ноутбуке](notebooks/inspect_corpus.ipynb).
