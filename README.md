# Black Hole Ray Tracer

An interactive black hole visualization and ray tracer built in Python using `NumPy`, `Numba`, and `Matplotlib`.

This project simulates the bending of light in the gravitational field of a Schwarzschild black hole, including an accretion disk with realistic color gradients.  
It features a **fast preview window** with camera controls and a **progressive rendering window** for ray-traced output.

---

## Features

- **Physically-motivated ray tracing** in the Schwarzschild metric.
- **Dynamic RK2/RK4 integrator switching** for performance without sacrificing accuracy near the event horizon.
- **Progressive rendering** with stride-based passes for immediate feedback while rendering.
- **Interactive preview**:
  - Pan/orbit camera with left mouse drag.
  - Zoom in/out with scroll wheel.
  - Adjustable field of view.
- **Accretion disk shading**:
  - Inner radius = red.
  - Outer radius = yellow.
  - Smooth gradient in between.
- Event horizon and escaping rays rendered as black.

---

## Usage

Run main.py in the src/3D directory using your preferred version of python with the below dependencies.

---

## Requirements

- Python 3.10+
- `numpy`
- `numba`
- `matplotlib`

You can install dependencies with:

```bash
pip install numpy numba matplotlib
