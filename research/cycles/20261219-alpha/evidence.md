# Джерела, перевірки й межі • 19.12.2026

## Історія

Вихідні [стан і докази](../../../docs/research/resting_eeg/STATE.md) залишено на місці. [Пілот референсу](../../../docs/research/resting_eeg/pilot_reference_v1/pilot_report.md) вже перевірено того самого дня. Збіг SHA-256 старого QC й коду з [фіксацією](../../../docs/research/resting_eeg/pilot_reference_v1/freeze.json), 218 різних записів від 109 людей, одна пара на ID. У попередньому тесті оцінено всі 73 тестові пари. Жодної з них не резервуємо знову.

Окремий eeg_reviewer перевірив три завершені діагностики без запуску C2. З [журналом](../../../docs/research/resting_eeg/pilot/change_log.md) узгоджено перервану обробку, корекцію зміщення, подальший [облік](../../../docs/research/resting_eeg/pilot/data_audit.csv) 220 декодованих HBN і 213 LEMON та [відновлення кешу](../../../docs/research/resting_eeg/pilot_c2_directions/direction_report.md). Усі прочитані записи лишаються даними розробки.

| Перевірка | Арифметика та межа |
|---|---|
| [Внутрішня перевірка LEMON](../../../docs/research/resting_eeg/pilot_c2_lemon_diagnostic/metrics.json) | BA 13195/21172 = 0,62323, p = (1+1)/1000 = 0,002 за [перестановками](../../../docs/research/resting_eeg/pilot_c2_lemon_diagnostic/permutation_scores.csv). Внутрішня прогнозованість за заданого контролю. |
| [Напрямки](../../../docs/research/resting_eeg/pilot_c2_directions/metrics.json) | Із 28 пар середніх косинус −0,45623, кут 117,144°. Діапазон у звіті [−0,60878, −0,06614]. Повтори та хеш коду відсутні, межі повторно не обчислено. |
| [Аудит прогнозів](../../../docs/research/resting_eeg/pilot_c2_transfer_score_audit/metrics.json) | Зі [збережених повторів](../../../docs/research/resting_eeg/pilot_c2_transfer_score_audit/bootstrap_scores.csv) перевірено 6 інтервалів. Основний [0,34891, 0,52336], напрямок невизначений. Старі індивідуальні логіти недоступні. За [первинним результатом](../../../docs/research/resting_eeg/pilot/metrics.json) ΔBA −1,37 в. п. C2 закрито. |

У Git раніше потрапили індивідуальні таблиці та шляхи C2. Їх не змінювали. Для нового циклу файли з ID тільки локально в ігнорованій теці data/20261219-alpha/. [Реєстр](../../../docs/research/article_evidence_registry.md) також фіксує MIPDB і ds006780, а [портфель](../../../docs/research/resting_eeg_portfolio_20261130_uk.md) — використання похідних матриць Wirsich. Ці люди не є резервом цього дизайну.

## Джерела поділу

- [EEGMMIDB 1.0.0](https://physionet.org/content/eegmmidb/1.0.0/) та [маніфест попереднього отримання](../../../docs/research/resting_eeg/pilot_reference_v1/acquisition.json). Доступні R01 (EO), потім R02 (EC). Решта серій виключена за дизайном.
- [OpenNeuro ds005385 1.0.3](https://doi.org/10.18112/openneuro.ds005385.v1.0.3), [CC0](https://raw.githubusercontent.com/OpenNeuroDatasets/ds005385/6a558cd5852503e66df9ac7fdac2f3a7f4ed5f12/dataset_description.json), [опис](https://doi.org/10.1038/s41597-024-03797-w), [README, Task organization і Notes](https://github.com/OpenNeuroDatasets/ds005385#notes). У Dortmund спочатку EC, потім EO. Застереження про EDF враховано у [специфікації](log.md). Згадки в [старій інвентаризації](../../../docs/research/resting_eeg_topic_search_20261123_data_audit.json) та [огляді](../../../docs/research/resting_eeg_portfolio_20261130_evidence.json) стосуються метаданих. У журналах запусків проєкту не знайдено аналізу цих сигналів. Доступні публікації з агрегатами інших показників цієї когорти. Ідентичність людей між різними дослідженнями й спорідненість не верифіковані. R і T з одного випуску не давали б двох окремих зовнішніх перевірок.
- Відсіяно на рівні метаданих [Wang](https://doi.org/10.1038/s41597-022-01607-9) через відмінну обробку EO та [ds007358](https://www.nemar.org/dataset/on007358) через відсутність потрібних позначень у перевірених таблицях. Жодних сигналів із цих джерел не відкривали.

## Пошук до D

19 грудня, eeg_researcher, web__run. Запити для найближчих пояснень

- `EEG alpha "subsequent" non-overlapping epoch "lowest power" selection alpha band exclusion eyes closed eye opening reactivity broadband power next window`
- `EEG "excluding the alpha band" artifact selection "alpha power" least power clean window eyes closed next epoch`
- `EEG eyes closed eyes open alpha amplitude envelope autocorrelation long range temporal correlations`
- `"RELAX" "alpha" resting eyes open eyes closed alpha blocking preprocessing EEG`

1. Hill та ін., [RELAX-Jr: An Automated Pre-Processing Pipeline for Developmental EEG Recordings](https://pmc.ncbi.nlm.nih.gov/articles/PMC11456615/), §§2.5.5 і 3.5, рис. 8–9. У 136 дітей HAPPE давав меншу різницю пікової альфа-потужності між станами за інші процедури. Змінювали цілі процедури обробки. Саме роль смуги відбору для окремого наступного вікна не виділено.
2. Nikulin і Brismar, [Long-range temporal correlations in alpha and beta oscillations: effect of arousal level and test–retest reliability](https://doi.org/10.1016/j.clinph.2004.03.019), §§2.1, 3.1–3.2, рис. 3–4. Вивчали тривалі залежності огинаючої у 12 людей на двох візитах, масштаби 5–80 с. Неперекриття само собою незалежності не дає. Така залежність можлива і в контролі через 24 с.

Researcher прочитав зазначені частини PDF. Координатор звірив результат Hill за доступним фрагментом PMC та [опис Nikulin](https://pubmed.ncbi.nlm.nih.gov/15261868/). Це цільова перевірка прецедентів до D. Пріоритет не встановлено.

## Рецензія питання до D

Мінімізація суми двох складників проти мінімізації лише одного обмежує інший у відібраних вікнах. Проте вона не визначає знак міжстанової різниці логарифмів у наступному вікні. Другі половини не входять до множини кандидатів на відбір. Прийнято пропозицію Reviewer про віддалений контроль та відкинуто необґрунтований поріг 0,5 дБ. Без рандомізації порядку очних станів і вимірювання артефактів немає підстав тлумачити зміни як фізіологічний механізм.

## Перевірка розподілу до d01

[Метадані m01](runs/m01/summary.json), [код](runs/m01/manifests.py), [доступ і витрати](runs/m01/access.json). Координатор повторно перевірив SHA-256 чотирьох локальних списків і порядок за seed. Є 608 пар з потрібними позначеннями каналів, 208 людей також мають другий візит. Перші 64 і наступні 80 ID після впорядкування не перетинаються. Залишилося 464 без призначення. За 3264 різними контрольними сумами файлів у дереві не виявлено дублікатів EDF. Це перевірка покажчиків git-annex. Самі файли Dortmund не завантажувались на етапі поділу.

За метаданими повні пари R зайняли б 3 135 552 688 Б, T — 3 890 743 360 Б. З довжин 128 і 160 файлів випливає сумісність із заголовком 16 896 Б та 130 000 Б на секунду (тривалість за таблицею або на секунду довша). Для середніх 48 с з округленням до цілих записів EDF оцінка становить до 817 522 688 Б на R та 1 021 903 360 Б на T, якщо формат підтвердиться. HEAD одного файлу поза поділом повернув Accept-Ranges bytes, збіг розміру та нуль байтів тіла. Час реального доступу до діапазонів невідомий. Часткове читання не дає змоги перевірити SHA-256 цілого EDF. Без однозначної відповіді 206 і контролю діапазону потрібна зупинка.
