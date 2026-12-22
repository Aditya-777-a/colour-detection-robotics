# Colour Detection — Smart Robot Vision

Real-time colour detection and colour naming from a live camera, written in
C++ with OpenCV. Built as the first module of a low-memory smart-robot vision
system: no cloud API, everything runs locally on the CPU, and the whole
program uses well under 1 GB of RAM (about 160 MB measured on the
development laptop).

The program does more than draw boxes around colours. It names the colour of
small regions across the whole frame (a 12×7 grid), corrects itself for
changing light, and reports where a coloured object is so a robot could
steer toward it.

## Features

**Live colour segmentation** in HSV space (red, orange, yellow, green,
  blue, purple presets), with morphology cleanup and connected-component
  feature extraction (bounding box, centroid, area, fill ratio).

**Colour naming grid** — every cell of a 12×7 grid is named from its
  median colour (for example `grey`, `skin`, `d-brn`, `white`). Saturation
  is judged before hue, so grey walls and shirts are not misread as green
  or yellow in poor light.

**Automatic light control** — a supervisor measures scene brightness and
  smoothly adjusts gamma, white-balance gains, and black-level offset in a
  single lookup-table pass. No flicker, no manual tuning when the room
  light changes.

**Click-to-sample** — click any object (or press `c` for the centre) and
  the program builds a tight colour range from the median HSV of that patch
  and tracks only that colour.

**Position output** — normalised x/y (−1 to +1) and a steering-angle
  estimate for robotics use.

**Honest numbers** — the percentage shown for an object is its fill
  ratio, not a fake neural-network confidence. The HUD shows real FPS,
  processing time, peak RAM, light level, and gamma.

## Requirements

- A webcam
- C++17 compiler
- CMake 3.16 or newer
- OpenCV 4.x (core, imgproc, highgui, videoio)

No other libraries. No internet connection at runtime.

## Build and run

### Linux (Ubuntu/Debian)

```bash
sudo apt install -y libopencv-dev cmake g++
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/colour_detect
```

### macOS

```bash
brew install opencv cmake
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/colour_detect
```

On first run macOS will ask for camera permission for your terminal app;
allow it in System Settings → Privacy & Security → Camera.

### Windows

Install [OpenCV](https://opencv.org/releases/) and
[CMake](https://cmake.org/download/), then in a terminal:

```bat
cmake -S . -B build -DOpenCV_DIR=C:\path\to\opencv\build
cmake --build build --config Release
build\Release\colour_detect.exe
```

Replace `C:\path\to\opencv\build` with the folder where you extracted
OpenCV (the one containing `OpenCVConfig.cmake`).

## Controls

| Key | Action |
| --- | --- |
| `q` / `Esc` | Quit |
| `g` | Toggle colour-naming grid |
| `d` | Toggle detail panel |
| `o` | Toggle object boxes |
| `m` | Mask view |
| `a` | All preset colours |
| `t` | Sampled target only |
| `c` | Sample centre colour |
| Mouse click | Sample that point's colour |

## How it works

```text
camera (640×360 MJPG, latest frame only)
  -> light supervisor (brightness, gamma, white balance, black level)
  -> 3×3 median filter (noise removal)
  -> BGR to HSV
  -> threshold per colour (segmentation)
  -> morphology open + close (specks out, holes filled)
  -> connected components (box, centroid, area, fill ratio)
  -> reject small / thin / hollow blobs
  -> 2-frame confirmation + smoothed centroid (no flicker)
  -> draw grid names, boxes, HUD; discard the frame
```

640×360 is deliberate: it is 9× less work than 1080p for almost no loss in
colour or position accuracy, which is what makes this viable on low-end
hardware such as a Raspberry Pi class board.

## Measured performance

On the development laptop (Ubuntu 24.04, Intel i5-13450HX):

- Peak RAM: about **162 MB**
- Frame rate: about **20 FPS** in low indoor light (limited by camera
  exposure, not processing)
- Colour naming verified accurate at 50 cm to over 100 cm and from
  different angles

Your numbers will differ with your camera and lighting; the HUD prints
them live.

## Project structure

```text
main.cpp         the whole program
CMakeLists.txt   build configuration
README.md        this file
```

## Roadmap

This is module one of a smart-robot vision system. Planned modules, each
as its own small program first: shape detection, person detection,
object detection with names, and OCR — merged only after each works alone
within the memory and frame-rate budget.

## License

MIT — see `LICENSE` if present, otherwise free to use with attribution.