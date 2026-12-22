# Результаты теста моделей на отложенных снимках

## Пшеница (stage10)
Всего снимков: 149 | Правильно: 122 | Ошибок: 27 | Точность: 81.9%
По классам (правильно / всего):
  brown_rust     11/19  (58%)
  healthy        12/18  (67%)
  mildew         19/24  (79%)
  septoria       45/52  (87%)
  yellow_rust    35/36  (97%)
Самые частые ошибки (истина → ответ):
  septoria → yellow_rust: 5
  mildew → septoria: 4
  brown_rust → yellow_rust: 3
  brown_rust → healthy: 3
  healthy → septoria: 2

## Ячмень (barley2)
Всего снимков: 455 | Правильно: 411 | Ошибок: 44 | Точность: 90.3%
По классам (правильно / всего):
  net_blotch     132/151  (87%)
  scald          126/151  (83%)
  healthy        153/153  (100%)
Самые частые ошибки (истина → ответ):
  scald → net_blotch: 25
  net_blotch → scald: 17
  net_blotch → healthy: 2

## Кукуруза (maize)
Всего снимков: 288 | Правильно: 276 | Ошибок: 12 | Точность: 95.8%
По классам (правильно / всего):
  fall_armyworm  76/79  (96%)
  gray_spot      79/82  (96%)
  healthy        54/54  (100%)
  blight         67/73  (92%)
Самые частые ошибки (истина → ответ):
  fall_armyworm → blight: 3
  blight → fall_armyworm: 3
  blight → gray_spot: 3
  gray_spot → blight: 2
  gray_spot → healthy: 1
