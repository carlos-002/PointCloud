# PointCloud: 3D reconstruction from video

**English** | [Português](README.pt.md)

A project that turns a video into a **3D point cloud** and shows it in the browser, building up along the camera's path.

## Purpose

This project was made **for learning purposes only**: to understand how positions and distances can be obtained from images. It is not meant for accurate measurements.

I could have used artificial intelligence libraries or other ready-made tools. I chose classical geometry, with **OpenCV** and **NumPy**, in order to understand each step of the process.

## How it works

1. Reads the video frames.
2. Tracks the same details from one frame to the next.
3. Works out how the camera moved.
4. Computes the distance to each point by triangulation.
5. Shows the result in 3D with **Three.js**.

When depth cannot be measured (for example, if the camera only rotated), it shows an **approximate** version, where the relief is estimated. Even in the measured version, some small holes are filled with estimated points.

## Features

- **Automatic:** uses the newest video in the `Videos` folder (by modification date), and the scene appears while it is being built.
- **Two views:** map (from outside, with the path and the camera) and first-person.
- **Video image** at the top, following the path.
- **Hole filling:** after the first run it makes extra passes, up to six in total. The last one estimates the small holes.
- **Sky:** shown as a distant dome in first-person view, with no measured distance.
- **360 video:** detected automatically if equirectangular (width twice the height).

## Structure

| File or folder | Role |
|---|---|
| `app.py` | Starts the application |
| `pointcloud/aplicacao.py` | Watches the `Videos` folder and coordinates everything |
| `pointcloud/reconstrucao.py` | Walks through the video and computes the camera pose |
| `pointcloud/seguimento.py` | Tracks points between frames |
| `pointcloud/geometria.py` | Geometry and triangulation |
| `pointcloud/pontos.py` | Creates, fills and cleans the points |
| `pointcloud/ceu.py` | Detects and stores the sky |
| `pointcloud/video.py` | Reads videos, including 360 |
| `pointcloud/aproximado.py` | Fallback with estimated relief |
| `pointcloud/publicacao.py` | Writes the results for the page |
| `pointcloud/servidor.py` | Local server and page notifications |
| `testes/` | Automated tests |
| `cenario.html` | 3D viewer |
| `requirements.txt` | Required Python libraries |
| `Iniciar.bat` | Automatic start on Windows |
| `Videos/` | Input videos (created automatically if missing) |
| `saida/` | Temporary results (deleted on every start) |

The `.gitignore` file should exclude `.venv/`, `__pycache__/`, `saida/` and `Videos/`, so that Git does not store temporary files or large videos.

## Requirements

- Python 3
- Internet connection (first installation and loading Three.js)
- A browser with WebGL

## How to run

Put a video (`.mov`, `.mp4`, `.m4v` or `.avi`) in the `Videos` folder. Then choose one of the options below.

### Windows, automatic

Double-click `Iniciar.bat`, or type in the terminal:

```
.\Iniciar.bat
```

### Windows, manual

Installation is only needed the first time:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

To run:

```
.venv\Scripts\python app.py
```

### macOS or Linux (not tested on macOS)

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

The browser opens by itself. To stop, press **Ctrl+C** in the terminal.

## Tests

From the project folder:

```
.venv\Scripts\python -m unittest discover -s testes -t .
```

On macOS or Linux, use `.venv/bin/python`.

## Controls

The interface is in Portuguese; the on-screen names are shown in parentheses.

| Control | Action |
|---|---|
| Drag | Rotate the map or turn your head |
| Mouse wheel | Zoom (map) or walk (first-person view) |
| Space | Stop or continue |
| First-person / map view (*Ver pelos olhos / Ver mapa*) | Switch views |
| Position bar | Jump to a point on the path |
| Restart (*Recomeçar*) | Go back to the start |
| Look back / Look ahead (*Olhar para trás / Olhar em frente*) | Change viewing direction |
| Speed (*Velocidade*) | How fast the path plays |
| Pause improvement (*Pausar melhoria*) | Stop filling holes |
| Lens (*Lente*) | Match the camera's field of view and rebuild |
| Group points / Points (*Agrupar pontos / Pontos*) | Point density and size |
| Shadows (*Sombras*) | Brighten dark areas |

## Troubleshooting

| Problem | What to do |
|---|---|
| `No module named 'cv2'` or `.venv` is not recognised | Recreate the environment (commands below) |
| A message asks for a video | Put a video in the `Videos` folder |
| "Aproximado" (approximate) appears | Film while moving the camera, with good light and texture |
| Bent or stretched scene | Try another option in the **Lente** (lens) menu |
| Slow browser | Increase **Agrupar pontos** (group points) |

To recreate the environment on Windows:

```
python -m venv --clear .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Filming tips

- Walk slowly, without sudden turns. The camera must move, not just rotate.
- Film in good light and in places with texture.
- Use one continuous video, with no cuts.

## Limitations

- The scale is not real: distances are not in metres.
- Error builds up over long paths, and the scene may bend.
- Sky, water, glass, plain walls and moving objects are hard to capture.
- Very wide lenses distort the result.