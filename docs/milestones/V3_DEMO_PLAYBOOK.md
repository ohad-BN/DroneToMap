# `V3` Flight Simulator Demo Playbook

> **Branch:** `devohad` · **Engine:** `DroneToMap V2` (`d2m_v2`)  
> **Recommended Showcase Scenes:**
> - **Outdoor Campus (`120 s`, `1.40M GS`, skybox + bilagrid):** `run-m2_5_0006_120s`
> - **Indoor Lab (`60 s`, `712k GS`, `98.3%` ray-hit walls):** `run-v2_indoor_0006_150_210`
> - **Outdoor Hero (`25 s`, `986k GS`, `339 FPS`):** `m10_5_hero_0006_25s`

---

## 1. One-Click Launch
1. Double-click `scripts\launch_app.bat` (or run `.\scripts\launch_app.ps1` in PowerShell).
2. Open **`http://127.0.0.1:5173`** in Chrome/Edge (plug in your **Xbox Controller** anytime — hot-plug supported).
3. Open any showcase scene (`run-m2_5_0006_120s` or `run-v2_indoor_0006_150_210`) and click **Simulator** in the top mode pill.

---

## 2. Controls Cheat-Sheet (Xbox Controller & Keyboard)

| Action | Xbox Controller (`Mode 2` Default) | Keyboard |
| :--- | :--- | :--- |
| **Throttle (Up / Down)** | `Left Stick Y` | `Space` / `Ctrl` (or `R` / `F`) |
| **Yaw (Turn Left / Right)** | `Left Stick X` | `Q` / `E` |
| **Pitch (Forward / Back)** | `Right Stick Y` | `W` / `S` or `↑` / `↓` |
| **Roll / Strafe (Left / Right)** | `Right Stick X` | `A` / `D` or `←` / `→` |
| **Boost / Precision Slow** | `RT` / `LT` | `Shift` (Boost) |
| **Pause & Real 360° Footage** | **`A`** | **`V`** (or HUD `360° Photo` button) |
| **Emergency Hover Brake** | **`B`** | **`B`** |
| **Reset / Return-to-Home (`RTH`)** | **`X`** (Tap = Reset, Hold = `RTH`) | **`X`** (Reset) / **`H`** (`RTH`) |
| **Cycle Camera (`FPV / Chase / LOS`)** | **`Y`** | **`C`** |
| **Cycle Flight Mode (`N / S / M`)** | **`LB`** | **`N`** or **`1` / `2` / `3`** |
| **Toggle Virtual Course / Hitboxes** | **`RB`** (Course) / **`View`** (Hitboxes) | `Sim Setup` Drawer (**`Tab`**) |

---

## 3. Professor Demo Flow (3–4 Minutes)
1. **Outdoor Campus (`run-m2_5_0006_120s`):**
   - Switch to **Simulator** (`N` Mode) and fly with the Xbox controller — highlight smooth `yaw`/`pitch`/`roll`, **DJI OSD HUD** (compass tape, artificial horizon, `H`/`H.S`/`V.S`/`D`, **360° obstacle radar**), and **Path Gates** checkpoints.
   - Toggle **Sport (`S`)** and **Acro (`M`)** modes, then switch camera views (`FPV` → `Chase` → `LOS`).
   - Fly near a building to show **real voxel collision + Xbox rumble** (toggle `Show Hitboxes / Voxels` in `Tab` drawer to reveal the 3D wireframe!).
2. **Pause & Real 360° Street View (`V` / Xbox `A`):**
   - Pause mid-flight and press **`A`** (`V`) → opens the **nearest real captured dual-fisheye 360° photo** aligned to your exact look direction.
   - Rotate 360°, zoom in/out, step `Prev / Next` frames, and slide **A/B vs 3DGS**!
3. **Indoor Lab (`run-v2_indoor_0006_150_210`):**
   - Fly inside the room showing enclosed wall/floor/ceiling collisions (`98.3%` ray-hit) and use **A/B 360° Street View** to compare the 3DGS reconstruction directly against the crisp real wall posters & floor!
