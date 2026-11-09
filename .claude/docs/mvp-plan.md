# MVP plan: 3D World Simulator na SO-101

Cel: pokazac, ze caly potok dziala od poczatku do konca (dane -> format -> trening). Jakosc wynikow nie jest celem.

## Sprzet (to co mamy)
- SO-101: leader (ruszamy recznie) + follower (kopiuje ruch)
- 2x kamerka Trust Tyro Full HD (RGB, bez glebi), planowo jako stereo na jednej listwie
- Znacznik ArUco (wydruk) do kalibracji
- Trening: klaster WCSS (GPU CUDA)

## Etap 0: srodowisko
- [ ] Postawic LeRobot lokalnie (uv, Python 3.11)
- [ ] Skalibrowac ramiona SO-101 (leader + follower) wg instrukcji LeRobot
- [ ] Sprawdzic dostep do WCSS i dostepne GPU (arch, VRAM)
- Gotowe gdy: teleop dziala, follower powtarza ruch leadera

## Etap 1: nagrywanie bez glebi
- [ ] Podlaczyc 1 kamerke do LeRobot
- [ ] Nagrac kilka epizodow: obraz + kąty silnikow w jednej petli (stala liczba klatek/s)
- [ ] Sprawdzic, ze kazda klatka ma swoj odczyt ramienia
- Gotowe gdy: dataset z obrazem i ruchami ramienia da sie odtworzyc

## Etap 2: stereo i glebia
- [ ] Zamocowac 2 kamerki sztywno na jednej listwie (6-10 cm odstepu)
- [ ] Wylaczyc autofokus i auto-ekspozycje (jesli Tyro pozwala)
- [ ] Zsynchronizowac kamerki programowo (znaczniki czasu)
- [ ] Skalibrowac stereo (OpenCV, szachownica)
- [ ] Policzyc glebie (StereoSGBM) i chmure punktow 3D
- Test go/no-go: czy glebia stolu z klockiem ma sens
- Plan B: glebia z modelu AI (np. Depth Anything), niedokladna, ale do testu potoku wystarczy

## Etap 3: kalibracja wzgledem ramienia
- [ ] Wyznaczyc pozycje kamery wzgledem podstawy robota (ArUco na chwytaku, OpenCV)
- [ ] Zamocowac kamery na stale po kalibracji
- [ ] Zaimplementowac FK z URDF SO-101: katy silnikow -> pozycja chwytaka (7 wymiarow akcji)

## Etap 4: konwerter do formatu modelu
- [ ] Zapisac dane w formacie HDF5 oczekiwanym przez kod autorow (zob. notes/3d-world-simulator.md)
- [ ] Dopisac wpis zadania w `tasks.py` (tactile=False, zakres stolu)
- [ ] Wygenerowac wlasne etykiety robota i maski chwytaka (autorzy ich nie wydali) - najwieksza praca
- Gotowe gdy: loader z repo autorow wczytuje nasz dataset bez bledow

## Etap 5: pierwszy trening
- [ ] Skonfigurowac srodowisko na WCSS (spconv, gsplat, torch)
- [ ] Trening autoenkodera, potem dynamiki (zacząć od malej siatki i malej liczby epok)
- Gotowe gdy: uruchamia sie, a strata spada

## Co NIE wchodzi w MVP
- Wyniki jak w paperze (potrzeba ok. 200 epizodow i dobrej glebi)
- Czujniki dotyku
- Sterowanie robotem przez model
- Kod inferencji i rollout (autorzy nie wydali, piszemy pozniej)
- Planowanie (MPPI) i polityki

## Ryzyka
- Brak licencji w repo autorow: niejasne prawo do reuse i zmian
- Etap 4 moze sie zatrzymac na etykietach robota i maskach
- Glebia ze stereo z tanich kamerek moze byc za slaba (plan B wyzej)
- Kod wymaga CUDA, lokalnie na Macu nie uruchomimy treningu

## Po MVP
- Kupic Intel RealSense D435 (ok. 375 USD) i podmienic zrodlo glebi
- Wiecej epizodow i kamer
- Napisac inferencje i rollout
