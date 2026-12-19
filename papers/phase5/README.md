# Phase 5: Controlled Attribution in LLM-Driven Quality-Diversity Search

Рабочая рукопись для TMLR. Продолжаем её в LifeManifold на ветке `rq1`. Это отдельная работа: черновик Q1 в [`artifacts/manuscript/`](../../artifacts/manuscript/) и зарегистрированный протокол Phase 3 не заменяются и не меняются.

## Рукопись

1. [Abstract](manuscript/abstract.tex)
2. [Introduction](manuscript/introduction.tex)
3. [Background and Related Work](manuscript/background.tex)
4. [Controlled Attribution Procedure](manuscript/attribution.tex)
5. [Tasks and Experimental Design](manuscript/experimental_design.tex)
6. [Confirmatory Results](manuscript/results.tex)
7. [Robustness, Initialization Sensitivity, and Resource Use](manuscript/supplementary_results.tex)
8. [Archive and Repair Diagnostics](manuscript/archive_diagnostics.tex)
9. [Discussion](manuscript/discussion.tex)
10. [Limitations](manuscript/limitations.tex)
11. [Artifact and Reproducibility](manuscript/artifact.tex)
12. [Conclusion](manuscript/conclusion.tex)

Рабочие разделы готовы. Далее по [плану](PAPER_PLAN.md) — сквозная сверка рукописи и подготовка отдельного анонимного пакета.

### Локальная сборка PDF

Из корня LifeManifold запустите:

```sh
make -C papers/phase5 pdf
```

Нужны `make`, `curl`, `latexmk` и TeX Live с `pdflatex`, BibTeX, Latin Modern, `fvextra` и `placeins` (на Debian/Ubuntu: `latexmk lmodern texlive-latex-extra texlive-fonts-recommended`). При первом запуске `make` скачивает закреплённую версию [официального стиля TMLR](https://github.com/JmlrOrg/tmlr-style-file) в игнорируемый каталог `build/`. Главный файл — [`phase5.tex`](phase5.tex), результат — `build/phase5.pdf`. Для сборки не нужны данные прогонов или API-ключ.

Сборка использует режим анонимного рецензирования и подключает приложения после библиографии. Не включайте рабочий план в анонимную подачу. Перед подачей отдельно проверьте анонимность PDF и supplementary; хеши промптов выводятся только при явном определении `\PhaseFiveShowPromptHashes`.

## Код и данные

Не дублируйте анализ в папке рукописи. Используйте [описательный анализ](../../scripts/confirmatory_descriptives.py), [диагностику архива](../../scripts/archive_diagnostics.py) и [ресурсный расчёт §8](../../scripts/_section8_bundle.py) из `scripts/` на той же ветке. Команды для локальных данных — в [README LifeManifold](../../README.md#analyze-saved-phase-4-runs). Рисунки из выходного каталога общего пересчёта можно скопировать в `papers/phase5/manuscript/figures/`.

Скрипт [проверки статистических решений](../../scripts/confirmatory_inference.py) пересчитывает Wilcoxon и Holm и сверяет их с замороженными записями. Общий пересчёт отдельно даёт чувствительность к глобальному Holm, exploratory interaction, интервалы для сравнения разрывов и экономии вызовов, а также рисунок с парными разностями по сидам. [Инструкция](../../docs/PHASE4_REANALYSIS.md) описывает манифест SHA-256 и закреплённое окружение. Для линии максимума на рисунке NAS дополнительно нужны компактная таблица валидационной точности и границы бинов. Для диагностики repair и играбельности только на поисковых предложениях нужны замороженная сетка Sokoban, нативный runner и закреплённый PCG Benchmark. Эти входы не требуются для остальных расчётов.

Описательные проверки coverage AUC, замен элит и распределения числа вызовов воспроизводятся по трассам скриптом [`review_trace_diagnostics.py`](../../scripts/review_trace_diagnostics.py). Гистограммы правок для F-B можно включить в локальный выпуск через `--include-edit-distances`: эта сборка берёт приватные журналы только как локальный вход и сохраняет в пакете одни агрегированные счётчики.

Данные не входят в этот каталог. Локальная сборка выпуска ещё не опубликована и не является анонимным supplementary. Для подачи потребуется отдельный экспорт без сырых журналов, ключей и git-истории.
