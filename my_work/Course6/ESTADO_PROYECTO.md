# Estado del proyecto: Capstone Course 6 (KUKA youBot)

> Fichero de trabajo para continuar desde aquí. **No incluirlo en el zip del
> entregable.**
> Última revisión: 2026-12-22.

## Contexto

- Proyecto final del curso *Modern Robotics*, Course 6, Mobile Manipulation
  Capstone. El youBot coge un cubo y lo deja en otro sitio; la simulación se
  ve en CoppeliaSim, Scene 6.
- Wiki: https://hades.mech.northwestern.edu/index.php/Mobile_Manipulation_Capstone
- **Forma de trabajo:** el código lo escribo yo. Claude revisa, explica y da
  pistas, pero no genera mi código. Excepciones, solo cuando las pido
  expresamente: tests, docstrings, README, gráficas y cambios concretos que
  le encargue.
- Carpeta de desarrollo original:
  `~/Desktop/robotics/packages/Python/tests/Course6/`. Tiene los `tests/`
  (158 tests). Su código solo difiere del entregable en los imports.
- Carpeta del entregable: `~/Desktop/bot/`, esta carpeta.
- **Sin tests en el entregable:** el proyecto no los pide. Se quitaron de la
  README y `pytest` se quitó de las dependencias.

## Estado: listo para entregar

### Estructura

```
README.md / README.pdf      README regenerado (Installation, Running, Results, Enhancements)
pyproject.toml, uv.lock, .python-version   4 dependencias: numpy, modern-robotics, pydantic, matplotlib
code/       *.py y youBot.json (sin __init__.py)
results/    best/  overshoot/  newTask/
ESTADO_PROYECTO.md          (no va en el zip)
```

### Código

| Fichero | Contenido |
|---|---|
| `segment.py` | `Vector`, `Rotation` (grados → rad) y `Segment` (articulación + eslabón; theta y límites en grados, max_theta_dot en rpm) |
| `arm.py` | `Arm`: cinemática directa, Blist, Jacobiano y límites articulares |
| `base_platform.py` | `BasePlatform`: F, odometría y ruedas (max_wheel_speed en rpm) |
| `bot.py` | `Bot`: `T_se`, Jacobiano 6×9, step, fila de 13 valores para el CSV |
| `trajectory_generator.py` | `Pose`, `PickAndPlace` (crea los 8 segmentos), `Move` y `TrajectoryGenerator` |
| `motion.py` | `Motion`: control feedforward + PI; si una articulación va a salirse de su límite, anula su columna del Jacobiano y recalcula con `pinv(J, 1e-3)` |
| `main.py` | CLI con `-c`, `-o` y `-p`. Escribe el CSV de Scene 6, `<output>_Xerr.csv`, las dos gráficas y una copia del JSON; crea las carpetas si no existen |
| `constants.py` | `DELTA_TIME = 0.01` |
| `youBot.json` | Robot, Kp/Ki, `initial_reference` y `pick_and_place` (grados, rpm, m, s) |

- **Imports sin prefijo** (`from motion import Motion`). Ya no hace falta
  `PYTHONPATH=.`: `python code/main.py` añade `code/` a la ruta de búsqueda.
  El antiguo paquete `code` chocaba con el módulo `code` de la librería
  estándar.
- **Error inicial** respecto a la referencia: 0.25 m y 32°. Cumple el mínimo
  de 0.2 m y 30°.
- **Trayectoria:** 2027 filas × 13 columnas, es decir, 20.26 s.
- El proyecto es puramente cinemático (control en velocidad, ec. 11.16); no
  requiere dinámica.

### Resultados (`results/`)

| Carpeta | Kp | Ki | Cubos (x, y, θ) | Observaciones |
|---|---|---|---|---|
| `best` | 8 | 0.1 | (1, 0, 0) → (0, −1, −π/2) | Sin sobreoscilación; error ≈ 0 en ~1 s |
| `overshoot` | 2 | 2 | por defecto | Sobreoscila unos 5 cm y converge antes de coger el cubo |
| `newTask` | 8 | 0.1 | (1, 1, 0.785398) → (1, −1, −1.570796) | Funciona sin problemas |

Cada carpeta tiene: `README.txt`, el CSV, `_Xerr.csv`, `_error.png`,
`_trajectory.png`, el JSON usado, `log.txt` (la primera línea es la orden
ejecutada) y el vídeo `.mp4`.

### Verificación (2026-12-22)

En una copia limpia (sin `.venv`), `uv sync` y las órdenes de los tres
`log.txt` desde la raíz: CSV y `_Xerr.csv` idénticos a los guardados, y la
salida coincide con los logs.

## Pendiente (opcional, no impide la entrega)

1. `pyproject.toml`: cambiar `name = "robotics"` y
   `description = "Test the Course6 robotic bot"`; borrar el grupo vacío
   `[dependency-groups]` / `dev = []`.
2. `main.py`:
   - `required=True` en `-c` y `-o` (sin argumentos sale
     `expected str, bytes or os.PathLike object, not NoneType`);
   - actualizar la `description` del argparse;
   - imprimir la ruta del `_Xerr.csv`.
3. `results/overshoot/README.txt`: corregir "before convergence before the
   cube is grasped".
4. Si se cambia `main.py` o la README: volver a comprobar los resultados y
   regenerar `README.pdf`.
5. Crear el zip sin `ESTADO_PROYECTO.md` ni `.venv`.

## Datos útiles

- **Ejecutar**, desde la raíz:
  ```bash
  uv sync
  uv run python code/main.py -c code/youBot.json -o results/best/scene6.csv -p results/best/scene6
  ```
- **Regenerar un log:**
  ```bash
  CMD="uv run python code/main.py -c results/best/scene6_config_youBot.json -o results/best/scene6.csv -p results/best/scene6"
  echo '$ '"$CMD" > results/best/log.txt
  $CMD 2>&1 | tee -a results/best/log.txt
  ```
- **Crear el zip**, desde la raíz:
  ```bash
  zip -r capstone.zip README.pdf code results pyproject.toml uv.lock .python-version -x '*/__pycache__/*'
  ```
- **Scene 6:** las poses de los cubos se introducen en el panel de la escena,
  antes de darle a *play*, como `x, y, θ` en **metros y radianes**. Tienen
  que coincidir con el JSON, que va en grados.
- **Ajuste de ganancias:**
  - tiempo de establecimiento ≈ 4/Kp;
  - ζ = Kp / (2√Ki); no hay sobreoscilación si Ki ≤ Kp²/4.
