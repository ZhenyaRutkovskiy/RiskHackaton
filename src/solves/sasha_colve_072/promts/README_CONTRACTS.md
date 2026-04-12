# Контракты промптов и связь с узлами LangGraph

Документ описывает **входы/выходы** каждого промпта, **точные значения полей маршрутизации** (`goto`), которые должны совпадать с `conditional_edges` в Python, и **поля `AgentState`**, куда пишет оркестратор.

Легенда: **JSON** — ответ должен быть одним объектом JSON без markdown-обёртки; **TEXT** — свободный текст по шаблону.

---

## Главный граф (`graph.py`)

`start` → `eda` → `generate_features` → `code_subagent` → `build_result` → END

---

## Подграф `start` (`start_graph.py`)

| Узел | Промпт | Тип выхода | Поле state | Примечание |
|------|--------|------------|--------------|------------|
| `build_context` | — | — | `dfs`, `data_summary` | Код, не LLM |
| `analyze_context` | `start/analyze_context.md` | JSON | `context` | Сейчас `ask()` без `json=True`; ответ хранится строкой — для строгой схемы лучше парсить JSON на стороне оркестратора |
| `primary_EDA` | `start/primary_eda.md` | TEXT (бриф для code) | `messages` | В state кладётся задача; JSON из `context` подставляется как текст |
| `data_preparation` | — | — | — | Заглушка |

---

## Подграф `eda` (`eda_graph.py`)

| Узел | Промпт | Тип выхода | Поле state | `goto` (роутер) |
|------|--------|------------|------------|-----------------|
| `genetate_new_idea` | `eda/generate_new_hypothesis.md` | TEXT | `prompt_to_code_agent` | — |
| `code_subagent` | см. code_subagent | JSON + исполнение | см. ниже | — |
| `analyze_outputs` | `eda/analyse_results.md` | JSON | `analyse_results`, `goto` | **`generate_new_hypothesis`** → узел `genetate_new_idea`; **`generate_features`** → END подграфа (переход к следующему этапу главного графа) |

Значения `goto` в JSON **должны быть буквально** (латиница, нижнее подчёркивание):

- `generate_new_hypothesis`
- `generate_features`

---

## Подграф `generate_features` (`generate_features_graph.py`)

| Узел | Промпт | Тип выхода | Поле state | `goto` / маршрут |
|------|--------|------------|------------|------------------|
| `generate_ideas` | `generate_features/generate_new_ideas.md` | JSON (рекомендуется) | `feature_ideas` | Сейчас ответ сохраняется строкой целиком |
| `generate_promts_to_exec_features` | `generate_features/think_and_extract_features.md` | TEXT | `prompt_to_code_agent` | — |
| `code_subagent` | — | — | — | — |
| `evaluate_features` | — | — | `validation_result` | CatBoost, не LLM |
| `analyze_results` | `generate_features/analyse_catboost.md` | JSON (рекомендуется) | `result_analysis` | Сейчас маршрут задаётся `input()` в коде; целевые ключи роутера: **`to_generate_ideas`** \| **`to_get_summary_to_build_result`** |

---

## Подграф `code_subagent` (`code_subagent_graph.py`)

| Узел | Промпт | Тип выхода | Обязательные поля JSON | `goto` |
|------|--------|------------|-------------------------|--------|
| `write_code` | `code_subagent/write_code.md` | JSON | `code_exec` (строка), `details` (массив строк) | — |
| `execute_code` (успех) | `code_subagent/run_code.md` | JSON | `goto`, `details` | `return_result` \| `write_code` |
| `execute_code` (ошибка) | `code_subagent/run_code.md` | JSON | `goto`, `details`; при ошибке также обновляется `prompt_to_code_agent` из `details` | `write_code` \| `return_result` |
| `return_result` | `code_subagent/return_results.md` | JSON | `summary`, `new_features`, `issues`, `next_action` | Поле `goto` в схеме промпта **не используется** роутером подграфа (маршрут задаётся только из `execute_code`) |

Исполнение кода: переменная `dfs` — `dict[str, pd.DataFrame]` в `locals`; глобальный контекст минимален — в сгенерированном коде нужны явные `import numpy as np`, `import pandas as pd` и т.д.

---

## Подграф `build_result` (`build_result_graph.py`)

| Узел | Промпт | Статус |
|------|--------|--------|
| `get_top5_final_features` | `build_result/build_top_5.md` | Промпт есть; узел в коде пока заглушка |

---

## Промпты без привязки к текущему `run.py`

- `start/preprocessing.md` — для будущей ноды preprocessing / передачи в code-блок.
- `eda/hui.md`, `generate_features/hui.md`, `build_result/hui.md` — черновики.

---

## Согласование имён файлов

Файл на диске: `generate_features/analyse_catboost.md`. В `generate_features_graph.py` путь должен совпадать с этим именем (вариант `analyze_catboost.md` без отдельного файла приведёт к `FileNotFoundError`).
