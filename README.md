
## `README.md`

```markdown
# ASR Post-Editing: адаптация oracle-guided fine-tuning к Top-1

Мини-проект по статье «Select or Rewrite: Oracle-Guided Fine-Tuning for Generative ASR Post-Editing from N-Best Hypotheses» (Liu et al., arXiv:2610.15056, 2026).

## Что это

Статья предлагает обучать LLM выбирать лучшую гипотезу из N-best (12 вариантов) или переписывать текст. В нашем корпусе N-best недоступен — Whisper X сохранил только Top-1. Поэтому мы адаптируем идею к Top-1: **детектор** (бинарная классификация «ошибка / норма») + **генератор** (переписывание ошибочного фрагмента в исправленный). Цель — проверить, повышает ли LoRA-дообучение точность исправления специфической лексики (имена, топонимы, термины, этнонимы) по сравнению с zero-shot.

## Структура репозитория

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── preparing_corpus.py        # подготовка данных (парсеры, нарезка, фильтрация, «норма», сборка датасетов)
│   ├── train_detector_.py         # обучение детектора (Colab, T4) — рабочая версия
│   ├── train_detector_x.py        # попытка локального запуска детектора (не дала результата)
│   ├── train_generator.py         # обучение генератора (Colab, T4)
│   ├── eval_detector_lora.py      # оценка LoRA-детектора (test 785)
│   ├── eval_generator_lora.py     # оценка LoRA-генератора (test 292)
│   ├── zero_shot_full.py          # zero-shot через Ollama (детектор + генератор)
│   └── wer_by_type.py             # WER по типам ошибок (генератор)
├── data/
│   ├── dataset_filtered.json      # 2 045 ошибок (name/toponym/term/ethnonym)
│   ├── dataset_no_errors.json     # 4 088 «норм» (2:1)
│   ├── dataset_generator.json     # train/val/test для генератора
│   ├── dataset_detector.json      # train/val/test для детектора
│   └── dataset_*_stats.json       # статистика
├── results/
│   ├── zero_shot_full_detector_metrics.json
│   ├── zero_shot_full_generator_metrics.json
│   ├── lora_detector_metrics.json
│   ├── lora_generator_metrics.json
│   └── lora_generator_wer_by_type.json
└── docs/
    ├── report.pdf                 # реферат
    ├── article.pdf                # текст статьи
    └── datasets_description.md    # описание подготовки данных
```

## Данные и модели

- **Корпус:** 38 пар «черновик Whisper X + чистовик» (горско-еврейские экспедиции), 48 958 raw-сегментов, 17 292 clean-реплики. Исходные интервью **не публикуются** по этическим соображениям.
- **Производные датасеты** (`data/*.json`) — включены в репозиторий.
- **LoRA-адаптеры** и **`dataset_blocks.json`** (~50 МБ) — на Google Диске: [ссылка].
- **Базовая модель:** `Qwen/Qwen2.5-7B-Instruct` (скачивается с HuggingFace).

## Как запускать

### Подготовка данных
```bash
python scripts/preparing_corpus.py
```
(в Colab; требует `json_raw`, `doc_clean`, `resources` на Google Диске)

### Zero-shot (Ollama)
```bash
python scripts/zero_shot_full.py
```
(требует запущенную Ollama с `qwen2.5:7b-32k`)

### Обучение LoRA (Colab, T4)
```bash
python scripts/train_detector_.py   # детектор
python scripts/train_generator.py   # генератор
```

### Оценка LoRA (Colab, T4)
```bash
python scripts/eval_detector_lora.py
python scripts/eval_generator_lora.py
python scripts/wer_by_type.py
```

## Результаты

**Детектор (test 785):**

| Метрика | Zero-shot | LoRA |
|---|---|---|
| Accuracy | 0.624 | **0.711** |
| Precision | 0.474 | **0.568** |
| Recall | 0.092 | **0.932** |
| F1 | 0.155 | **0.706** |

**Генератор (test 292):**

| Метрика | Zero-shot | LoRA |
|---|---|---|
| Avg WER | 0.951 | **0.484** |
| Exact match | 0.000 | **0.007** |

**Генератор по типам (LoRA):** ethnonym 0.385, term 0.386, name 0.542, toponym 0.606.

## Ограничения

- Корпус меньше, чем в статье (2 045 ошибок против 4–5 тыс.).
- N-best недоступен (Top-1) — select-ветка статьи не воспроизводится.
- QLoRA 4-bit (из-за 8 ГБ VRAM на ноуте / T4 в Colab).
- Validation loss рос в конце 2-й эпохе (переобучение).
- У детектора 207 ложных «ДА» (перестраховка).

## Ссылки

- Статья: arXiv:2610.15056
- Google Диск (адаптеры, `dataset_blocks.json`): https://drive.google.com/drive/folders/1p7qTnd-olw3miEAFXl1tDfzNzX0YfK_5?usp=drive_link
```
