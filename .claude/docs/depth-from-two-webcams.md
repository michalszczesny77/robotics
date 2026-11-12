# Glebia z 2 zwyklych kamerek (MVP)

Sprzet: 2x Trust Tyro Full HD (23637), RGB, USB 2.0, 1080p30, autofokus, ok. 64-73 st. FOV, brak sync. Scena: stol, 30-80 cm.
Cel: glebia "wystarczajaco dobra", zeby przetestowac potok. Koszt ok. 0 zl. Docelowo RealSense D435.

## Top 3

| # | Metoda | Gdzie dziala | Dokladnosc (szac.) | Licencja |
|---|--------|--------------|--------------------|----------|
| 1 | Stereo klasyczne: kalibracja OpenCV + StereoSGBM + filtr WLS | Mac, real-time | dobra na teksturze, dziury na gladkim stole | Apache-2.0 |
| 2 | Stereo z siecia: ta sama kalibracja + FoundationStereo / Fast-FoundationStereo | tylko CUDA (WCSS, offline) | ok. 1-3 cm na 60 cm | NVIDIA, tylko research (Fast-FS ma wariant komercyjny) |
| 3 | Glebia z 1 kamery: Depth Anything 3 Metric-Large lub MoGe-2, skala dopasowana do punktow stereo / ArUco | Mac (MPS) i CUDA | kilka cm, moze migotac miedzy klatkami | DA3 Metric-Large: Apache-2.0, MoGe: MIT |

Kolejnosc w MVP: 1 (go/no-go, sprawdza kalibracje) -> 2 (lepsza jakosc z tej samej kalibracji) -> 3 jako plan B / lata dziury.

- FoundationStereo: https://github.com/NVlabs/FoundationStereo, https://github.com/NVlabs/Fast-FoundationStereo (wejscie zrektyfikowane, rozmiar podzielny przez 32)
- Depth Anything 3: https://github.com/ByteDance-Seed/Depth-Anything-3 (glebia metryczna zalezy od ogniskowej: uzyc tej z kalibracji)
- MoGe: https://github.com/microsoft/MoGe

## Pulapki i porady
- **Autofokus Tyro psuje kalibracje.** Wylaczyc przez UVC (Linux: `v4l2-ctl`, macOS: uvc-util / CameraController). Trzeba sprawdzic recznie, czy sie da. To samo z auto-ekspozycja i balansem bieli.
- Baza 8-10 cm, sztywna listwa. Kalibracja: szachownica, min. 20 pozycji, blad reprojekcji < 0.3 px, sprawdzic ArUco w znanej odleglosci.
- Liczyc w 640x480 lub 960x540, nie w 1080p. Dwie kamerki w 1080p moga zapchac jeden kontroler USB 2.0, wiec kazda do osobnego portu.
- Brak sprzetowej synchronizacji: parowac klatki po znaczniku czasu, ramie ruszac wolno.
- Gladki stol -> polozyc matowa mate z wzorem (duzo pomaga SGBM).
- macOS: identyczne kamerki maja te sama nazwe; rozroznic po uniqueID (port USB), np. `cv2-enumerate-cameras`, i trzymac je w stalych portach.

Niezweryfikowane: dokladne liczby dokladnosci, czy Tyro pozwala wylaczyc autofokus, predkosc DA3 na MPS.
