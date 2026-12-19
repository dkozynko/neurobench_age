# Оцінка готовності рукопису до arXiv — 20 вересня 2026

**Висновок: робота має основу для наукового препринту, але поточну версію я ще не подавав би.** Потрібна цілеспрямована редактура, доповнення опису даних і методів та перевірка переносимості LaTeX. Нова модель або ще один великий експеримент не є автоматичною передумовою публікації цього обмеженого емпіричного дослідження. Водночас наявних результатів недостатньо для сильнішого твердження про перевагу складніших головок або їхню еквівалентність лінійному пробнику.

Прочитано всі розділи, основні таблиці й додатки; переглянуто верстку всіх 24 сторінок PDF та збільшені сторінки з анотацією, таблицями й бібліографією. Перевірено відповідні агреговані результати та реалізації bootstrap, Holm correction, calibration і головок. Навчання та статистичні розрахунки з індивідуальних прогнозів заново не виконувалися: цих прогнозів у компактному репозиторії немає. Чисту збірку на сервері arXiv не перевірено. Рукопис і його PDF не змінено.

arXiv проводить модерацію, а не наукове рецензування; прийняття гарантувати неможливо. Самодостатність наукового опису важлива навіть для препринту. [Офіційні правила модерації](https://info.arxiv.org/help/moderation/index.html).

**Що в роботі вже переконливе.**

- Є конкретне питання: як спосіб зчитування frozen REVE representations впливає на зовнішнє передбачення віку.
- Основне порівняння охоплює чотири головки, десять seeds і 75 учасників MIPDB; експеримент зі 126 учасниками ds006780 додає окрему, хоча вторинну, когорту.
- Висновок не підміняє невизначений результат доказом відсутності ефекту.
- Наведено Pearson, абсолютні помилки та калібрування. Це дає змістовнішу картину, ніж один найкращий коефіцієнт кореляції.
- Різниця між варіативністю навчання і невизначеністю через склад учасників справді є центральною темою дослідження.

Найсильніша історія роботи звучить просто: **модель може перевершувати базову в усіх десяти запусках навчання, але її перевага для нових учасників усе ще може бути невизначеною.** Друга конкретна знахідка: найвища кореляція і найменша помилка у роках належать різним головкам.

**Що виправити до подачі.**

1. **Додати базовий опис навчальної й тестових вибірок.** У [Datasets](../../manuscript/sections/datasets.tex:3) немає кількості HBN train/validation subjects для основного експерименту. У `study_summary.json` навіть зазначено `hbn_counts_retained: false`, тому число не можна просто відновити з наявної компактної таблиці. Числа 200/400/800 стосуються розширення й не замінюють опису основного навчання. Потрібні перевірені агреговані кількості, правило поділу, використані записи/умови, вік і обсяг EEG. Для зовнішніх когорт бажані фактичні вікові характеристики відібраної вибірки та зрозумілі причини виключень. Не потрібно публікувати ідентифікатори учасників.

2. **Описати ds006780 як дослідження людей, а не тільки як ідентифікатор сховища.** У бібліографії немає окремого запису для цього важливого набору. Офіційні метадані називають його *SFARI_EEG multi-paradigm dataset* і наводять DOI `10.18112/openneuro.ds006780.v1.0.0`. Поточний README описує вихідну когорту дітей 8–13 років; ці дані не можна без перевірки прирівнювати до характеристик саме відібраних 126 учасників. Вік особливо важливий для інтерпретації кореляції між когортами. Додати цитування фактично використаної версії, flow до 126 осіб і короткий, фактично підтверджений опис вторинного використання даних та умов доступу. Це рекомендація щодо повноти статті, а не твердження про універсальний обов'язковий розділ arXiv. [Метадані набору](https://github.com/OpenNeuroDatasets/ds006780/blob/main/dataset_description.json), [README](https://github.com/OpenNeuroDatasets/ds006780/blob/main/README).

3. **Уточнити одиницю незалежності ds006780.** Опис набору містить групу siblings of individuals with ASD. Це саме по собі не доводить, що в аналіз увійшли споріднені пари, але потребує перевірки: чи є серед 126 осіб члени однієї сім'ї? Якщо так, звичайний bootstrap окремих учасників може не враховувати сімейну залежність; потрібна відповідна кластерна перевірка чутливості або чітко описане обмеження. За наявними агрегатами це питання не вирішується. [Опис учасників](https://github.com/OpenNeuroDatasets/ds006780/blob/main/README).

4. **Зробити Methods достатніми для розуміння без читання коду.** У [Probe heads](../../manuscript/sections/methods.tex:21) варто додати невелику таблицю: шар, ознаки, learnable components і кількість параметрів. Агрегат містить 513 параметрів для обох linear heads, 2 561 для rich-statistics і 6 657 для multi-query. Передостанній шар не є збільшенням capacity — це окремий контроль вибору шару. Реалізація multi-query має learnable queries з детермінованою ініціалізацією; теперішнє формулювання може створювати враження, що queries залишаються фіксованими. Пояснити усереднення window predictions до одного прогнозу віку людини; протокол задає arithmetic mean, але текст цього явно не повідомляє. Визначити напрям калібрувальної регресії: `observed age = intercept + slope × predicted age`. Уточнити, які саме частини preprocessing спільні між EGI-128 і BioSemi-64, замість загальної фрази «preprocessing remained unchanged».

5. **Пояснити статистику простіше й точніше.** У [Methods](../../manuscript/sections/methods.tex:62) і першому абзаці [Discussion](../../manuscript/sections/discussion.tex:3) треба прямо сказати: sign-flip test описує seed contrasts на зафіксованій когорті, а bootstrap додатково змінює склад учасників. Тому малі p-values та інтервали з нулем не є двома взаємовиключними відповідями на одне й те саме питання. Реалізація використовує один і той самий ресемпл учасників для всіх обраних seeds; це варто записати явно. Назва «joint seed-and-subject bootstrap» точніше передає алгоритм, ніж неуточнене «hierarchical» при перехресній структурі seed × subject. Фразу «Holm ... in a fixed order» виправити: код сортує p-values, а наперед визначений порядок використовує для рівних значень. Тут знайдено неточність опису, а не помилку реалізації Holm.

6. **Дати читачеві справжній шлях до матеріалів.** [Code and data availability](../../manuscript/sections/reproducibility.tex:56) говорить, що матеріали «included», але не містить URL репозиторію чи архіву. Додати конкретне доступне місце, версію протоколу та інструкцію відтворення. Hash підтверджує тотожність файлу, але не замінює доступу до нього і сам собою не встановлює дату фіксації протоколу. Для твердження про наперед визначений аналіз корисний зрозумілий запис версії/хронології. Не називати його публічною preregistration, якщо її не було. Довгі hashes та опис атомарного запису артефактів перенести до додатка або репозиторію.

7. **Підготувати переносимі джерела LaTeX.** У [main.tex](../../manuscript/main.tex:25) шрифти зав'язані на абсолютний шлях macOS. Усі normal/bold/italic shapes посилаються на один regular Arial.ttf, тому в поточному PDF втрачається частина візуальної ієрархії. Після умовного fallback є ще безумовний `fontfamily{sysarial}`. Це не доведена відмова arXiv-компілятора, але поточний PDF не підтверджує переносимості такого коду. Потрібен стандартний шрифт і чиста перевірка пакета. Також файли з `../results/extensions/...` треба включити в самодостатній архів і узгодити шляхи з його коренем: arXiv компілює саме з кореня submission directory. Для документа, написаного в LaTeX, подавати потрібно джерела, а не тільки готовий PDF. [Правила форматів](https://info.arxiv.org/help/submit/index.html), [підготовка TeX](https://info.arxiv.org/help/submit_tex.html).

**Чому текст справляє враження надмірно сконструйованого.**

За стилем не можна встановити авторство або надійно визначити спосіб написання. Моя редакторська оцінка: окремі місця справді звучать шаблонно й неприродно. Це пов'язано з повторюваною манерою пояснення, а не з наявністю наукових термінів як такою.

У вихідних розділах приблизно 7 146 слів разом із LaTeX-командами. Слово `bounded` зустрічається 9 разів, `estimand` — 9, `exploratory` — 22, `predeclared` — 16. Конструкції `does not` і `do not` разом — 35 разів. Ці підрахунки не є «детектором AI»; вони лише ілюструють повторність мови.

Майже кожний важливий висновок супроводжується новим переліком того, чого він не доводить. Ті самі обмеження повторюються в Abstract, Introduction, Datasets, Results, Discussion, Limitations, Conclusion, Reproducibility та Supplement. Читач отримує багато запевнень у коректності протоколу, але мусить шукати просту відповідь: що порівнювали, що отримали і чому це важливо.

Окрема проблема — мова внутрішньої інженерної документації: `prediction identities`, `target-bearing finalization`, `exact completion marker`, `content-addressed auditability`, `fail-closed study lifecycle`. Такі подробиці можуть бути корисні для відтворення, але не повинні визначати тон наукової розповіді.

Я б орієнтувався на скорочення основної прози приблизно на 20–30% через усунення повторів. Це редакторський орієнтир, не вимога arXiv і не причина прибирати суттєві обмеження.

**Приклади природніших формулювань.**

| Нинішня фраза | Пропонований варіант |
| --- | --- |
| “Frozen-probe scores reflect both an encoder and the protocol used to read out its representations.” | “Performance with a frozen encoder depends on how its features are used for prediction.” |
| “The bounded practical contribution is an evaluation example…” | “In this study, the highest-correlation head was not the lowest-error head.” Далі окремим реченням пояснити невизначеність. |
| “The central result is a separation between favorable point estimates and stable external evidence.” | “All three candidates had higher mean correlations than the baseline, but every confidence interval included zero.” |
| “Under the predeclared conjunction…” | “Under our prespecified decision rule…” |
| “The primary secondary estimand…” | “The main comparison in this secondary analysis…” |
| “Changing the seed interrogates training variability on the observed subjects…” | “Repeating training with different seeds measures training variability on the same participants.” |
| “not a cryptographic guarantee of encoder-level independence” | “We could not independently verify whether any MIPDB recordings were used in REVE pretraining.” |
| “6,750 external prediction identities” | “6,750 predictions for the same 75 participants.” |
| “target-bearing finalization” | Назвати реальну дію, наприклад “before the external age labels were added to the analysis”, якщо це точно відповідає виконаному процесу. |
| “These artifacts provide content-addressed auditability and exact re-execution metadata…” | “The repository contains aggregate results and the information needed to check their provenance. Recomputing the participant-level metrics requires the external data and prediction files.” |

При скороченні не слід міняти “did not establish an improvement” на “did not improve”: друга фраза робить сильніший висновок, якого результати не підтримують. Так само необхідно зберегти розмежування основного аналізу і досліджень, спланованих після нього.

**Пропозиція назви.**

*Do More Expressive Probes Improve EEG Age Prediction? A Cross-Cohort Study with Frozen REVE*

Ця назва прямо називає питання, задачу і модель. Поточна “When More Expressive Probes Do Not Establish Stable External Gains” починається з абстрактного статистичного висновку й приховує конкретний предмет дослідження. Питальна форма також не перетворює невизначений ефект на доведений негативний результат.

**Приклад коротшої анотації — редакторський ескіз, не заміна файлу.**

> Do more expressive prediction heads improve age prediction from frozen EEG representations? We compared four heads using a fixed REVE encoder, the same Healthy Brain Network development split, and ten training seeds. The primary external evaluation included 75 MIPDB participants. The mean-pooled linear baseline achieved a mean Pearson correlation of 0.644. The three alternatives increased correlation by 0.008–0.032 on average, but all 95% confidence intervals included zero when both seeds and participants were resampled. None met our prespecified criterion for a reliable improvement. The head with the highest correlation differed from the head with the lowest prediction error. Exploratory analyses varied training-set size and representation layer on the same MIPDB participants. A separate evaluation on 126 participants from OpenNeuro ds006780 also found a positive mean difference at 800 training subjects, but its interval included zero. These results show why repeated training runs are not enough to assess uncertainty in external performance. Comparisons of frozen EEG representations should report the prediction head, training-set size, evaluation metric, and uncertainty across participants. Our findings apply to the tested REVE setup and do not establish equivalence between heads.

Цей ескіз залишає позитивні оцінки ефекту, невизначеність, другу когорту й межу висновку. Деталі precision gate та всіх додаткових експериментів можна описати в Methods і Results. Після відновлення точних HBN counts варто вирішити, чи включати розмір основного навчання також до анотації.

**Як скоротити структуру без втрати змісту.**

- **Introduction:** проблема → питання → конкретний внесок. Історію HBN R5 та benchmark-specific застереження залишити компактною приміткою в Methods/Appendix.
- **Datasets і Methods:** додати відсутні наукові подробиці; прибрати механіку збереження й хешування файлів. Не скорочувати Methods за рахунок відтворюваності.
- **Results:** основне порівняння, розходження метрик, короткий опис додаткових перевірок. Таблиці 2–3 та Figure 2 передають ядро результату. Для capacity analysis прямо сказати, що оцінки переваги зменшувалися, але endpoint contrasts 800–200 мали інтервали з нулем. Наявна одна adjacent MLP різниця 800–400 має інтервал нижче нуля; її можна точно описати як exploratory результат, не перетворюючи на загальний закон.
- **Discussion + Limitations:** один зібраний блок про невизначеність і межі переносу, замість повторення повного переліку після кожної знахідки. У Discussion рядок “All three analyses here reuse the same MIPDB cohort” уточнити, явно назвавши три MIPDB analyses: після доданого ds006780 читач може сприйняти його як твердження про всі експерименти.
- **Conclusion:** один короткий абзац. Прибрати повторний огляд кожного розширення та внутрішню тезу про те, що «нова модель не потрібна».
- **Reproducibility:** короткий абзац із URL, версією, доступністю даних; технічний audit trail — у додатку/репозиторії.

Внесок краще позиціонувати як конкретний контрольований приклад на EEG. Те, що seeds не замінюють незалежних учасників, не потрібно подавати як нову загальну теорію. Сильнішими є самі виміряні розбіжності між головками, метриками та режимами навчання.

**Окремі зауваження до PDF і бібліографії.**

- Поточний PDF має 24 сторінки. В оглянутій верстці не виявлено очевидного обрізання основних графіків; розміщення загалом придатне для читання, але потребує ущільнення.
- Figure 3 і Figure 9 використовують один і той самий `capacity_data_regime_delta.pdf`. Другий екземпляр прибрати, замінивши посиланням.
- Сторінки 21–22 відведені окремим графікам із великими порожніми полями. Це редакторська можливість скоротити документ, а не порушення правила arXiv.
- На сторінці 19 чотири дрібні таблиці; у таблиці 8 лишилися технічні назви на кшталт `endpoint_800_minus_200`. Замінити їх на “800 vs 200”, а `hidden_dim=4` на “4 hidden units”.
- Локальний `references.bst` фактично виводить сире поле author. Через це бібліографія читається як “Surname, Firstname and ...”, містить подвійні крапки для записів без venue, а ім'я Özgün відображається з буквальними лапками. Використати звичайний бібліографічний стиль і виправити кодування імені.
- Ім'я автора вже вказане. Старий пункт про заміну Anonymous у submission checklist не відповідає поточному рукопису. Афіліацію/контакт додати за реальним статусом автора, без вигаданих установ.
- Поточний лог не містить знайдених попереджень про undefined references/citations, але це не замінює збірки майбутнього submission archive.

**Рекомендована черговість.** Спочатку відновити перевірені HBN counts і доповнити опис когорт/головок; уточнити статистичні формулювання та питання спорідненості учасників. Потім скоротити повтори, переписати Abstract і Conclusion, додати доступні посилання на матеріали. Наприкінці виправити шрифт і бібліографію, зібрати самодостатній архів та перевірити його PDF. Якщо ці питання закриті, наявна обережно сформульована робота виглядатиме значно переконливіше як arXiv-препринт без необхідності штучно посилювати висновок.
