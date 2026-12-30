# Architecture

How DroneToMap turns a DJI Avata 360 recording into a scene you can fly through: the parts, the files between
them, the main classes, and what happens at run time. The diagrams describe the code on `main`.

- [System overview](#system-overview)
- [Files between the stages](#files-between-the-stages)
- [Class diagrams](#class-diagrams): [data](#data-models), [native engine](#native-engine), [server](#server-and-renderer), [simulator](#simulator)
- [Sequence diagrams](#sequence-diagrams): [reconstruction](#reconstruction-from-the-command-line), [one training step](#one-training-step-in-the-native-engine), [a job from the website](#a-job-from-the-website), [one simulator frame](#one-frame-in-the-simulator)
- [Design decisions](#design-decisions)

## System overview

```mermaid
flowchart LR
    OSV[".OSV recording<br/>two fisheye videos + flight data"]
    subgraph pipeline["Reconstruction (Python, C++/CUDA)"]
        direction LR
        EX["osv-extract<br/>keyframes, telemetry"] --> PO["d2m-pose<br/>camera positions"]
        PO --> TR["d2m-train"]
        TR -. "--engine python" .-> PY["PyTorch + gsplat trainer"]
        TR -. "--engine native" .-> NA["C++/CUDA engine"]
        PO --> SP["d2m-spirula<br/>Spirula Studio, a separate program"]
        PY --> OUT["splat.ply<br/>scene_bundle.json"]
        NA --> OUT
        SP --> OUT
        OUT --> CO["d2m-collision<br/>TSDF + ESDF + OBBs + hologram"]
    end
    subgraph app["Application"]
        direction LR
        API["FastAPI server<br/>jobs, files, rendering"] <-->|"REST, WebSocket"| UI["React website<br/>viewer and flight simulator"]
    end
    OSV --> EX
    CO --> API
    API -- "starts the stages as subprocesses" --> pipeline
```

| Part | Code | Responsibility |
|---|---|---|
| Extraction | `src/d2m/osv` | Demux the recording, decode telemetry, choose keyframes |
| Poses | `src/d2m/pose` | Features, matching, bundle adjustment, rolling shutter |
| Training | `src/d2m/gs`, `src/d2m/cuda_ops` | Image crops, Python trainer, evaluation, export |
| Spirula engine | `src/d2m/spirula` | Downloads the official Spirula Studio, checks the graphics card, hands over photos and cameras, runs it, saves its model as ours |
| Native engine | `native/` | The same training in C++/CUDA; see [its README](../native/README.md) |
| Blind spots | `src/d2m/blindspots` | Find and repair areas the flight did not see (optional) |
| Collisions & Physicality | `src/d2m/collision` | Multi-view depth consensus, TSDF + ESDF (`esdf_grid.bin`), Surface Nets proxy mesh (`tsdf_mesh.bin`), hallway-safe OBB hitboxes (`hitboxes.json`), optional local OWLv2 semantic labeling, and compact `D2MP` hologram point clouds (`hologram_points.bin`) |
| Scene contract | `src/d2m/bundle.py`, `src/d2m/course.py` | Files the simulator reads, with validation |
| Server | `src/d2m/api`, `src/d2m/foveated` | Job queue, file access, live rendering on the GPU |
| Website | `frontend/src` | Upload, job monitoring, viewer, simulator |

## Files between the stages

Every stage reads files and writes files, so each can be rerun or replaced alone.

| File | Written by | Contents |
|---|---|---|
| `manifest.json`, `front/`, `rear/` | `osv-extract` | Keyframe list with telemetry, and the fisheye images |
| `poses.json`, `cameras.npz`, `drone_mask.npz` | `d2m-pose` | Lens calibration, a pose for every keyframe, and the pixels where the drone sees itself |
| `splat.ply`, `scene.splat` | `d2m-train` | The model, full and compact |
| `path.json`, `frames_index.json` | `d2m-train` | The flown path; time, pose and images of every keyframe |
| `scene_bundle.json` | `d2m-train` | Lists the files of a scene: the contract with the simulator |
| `train_summary.json`, `train_benchmark.json` | `d2m-train` | Quality, time and memory |
| `collision_grid.bin`, `collision_meta.json` | `d2m-collision` | Occupied voxels |
| `floor_plan.png`, `floor_plan.json` | `d2m-train floor-plan` | The scene from above without its ceiling; its position and scale |
| `reflight.json`, `reflight.png` | `d2m-train reflight` | Places worth flying to again; the same on the floor plan |
| `flythrough.mp4` | `d2m-render video` | A smooth flight along the recorded path |
| `notes.json` | server | Notes pinned to points of the scene |
| `fog.ply` | `d2m-train defog` | The faint splats that were taken out of `splat.ply` because they hung in front of the surfaces |
| `reliability.npz` | `d2m-train reliability` | For every splat of `splat.ply`: how far it is from the photos, and how many keyframes show it |

Positions are metres in a right-handed east, north, up frame. Orientations are `w, x, y, z` quaternions that map
the drone's body axes to that frame. The server and simulator depend only on this contract, not on the engine
that made the scene.

## Class diagrams

Only the members that explain a class's role are shown.

### Data models

Pydantic models validate every JSON file when it is read and written.

```mermaid
classDiagram
    class OSVManifest {
        source_files
        streams
        calibration
        slice_start_s
        slice_end_s
    }
    class KeyframeEntry {
        frame_idx
        t_s
        front_path
        rear_path
        enu_pos_m
        att_wxyz
        omega_p95_deg_s
    }
    class PoseRigManifest {
        source_manifest
        enu_origin_m
        loop_edges
    }
    class LensIntrinsics {
        f, cx, cy
        k1 ... k4
    }
    class LensExtrinsic {
        R_cam_from_body_3x3
        t_cam_in_body_m
    }
    class PoseEntry {
        frame_idx
        t_s
        local_pos_m
        att_wxyz
    }
    class PoseSolveStats {
        mean_reproj_px
        sampson_median_px
        landmark_count
    }
    class SceneBundle {
        scene_id
        engine
        splat_path
        path_json
        frames_index_json
        collision_grid_bin
        extracted_dir
    }
    class FramesIndex {
        enu_origin_m
        frame_count
    }
    class FrameEntry {
        frame_id
        t_s
        pos
        quat_wxyz
        rel_front
        rel_rear
    }
    OSVManifest "1" *-- "*" KeyframeEntry
    PoseRigManifest "1" *-- "2" LensIntrinsics
    PoseRigManifest "1" *-- "2" LensExtrinsic
    PoseRigManifest "1" *-- "*" PoseEntry
    PoseRigManifest "1" *-- "1" PoseSolveStats
    PoseRigManifest ..> OSVManifest : solved from
    FramesIndex "1" *-- "*" FrameEntry
    SceneBundle ..> FramesIndex : names the file
    FramesIndex ..> PoseRigManifest : built from
```

### Native engine

```mermaid
classDiagram
    class Trainer {
        +run()
        +save(path)
        -step(i, view, images)
        -absorb_readback()
        -report(done, start)
    }
    class TrainConfig {
        iters
        max_splats
        lr_mean, lr_opacity, ...
        +set(name, value)
    }
    class Scene {
        views
        lens_w2c
        crop_rotation
        crop_masks
        geometry, colour
        +image_path(view)
    }
    class ImageStream {
        +next(device)
        -work()
        -load(step, slot)
    }
    class Renderer {
        +render(splats, camera, ...)
        +backward(rgb, alpha, d_rgb, ...)
        +visible()
    }
    class SplatStore {
        geometry, geometry_m, geometry_v
        colour, colour_m, colour_v
        count, capacity
        +params()
    }
    class Densifier {
        +refine(splats, settings)
        +clear_near_cameras(splats, centres, distance)
        +prune(splats, settings)
    }
    class LensParameters {
        exposure, pose
        +camera(view, half)
        +update_exposure(lens, gradient)
        +update_pose(view, gradient, lr)
    }
    class HostAdam {
        +step(parameters, gradient, lr)
    }
    class Masks {
        +mask(crop)
        +active(crop)
    }
    Trainer --> TrainConfig
    Trainer --> Scene
    Trainer *-- SplatStore
    Trainer *-- Renderer
    Trainer *-- Densifier
    Trainer *-- LensParameters
    Trainer *-- "2" Masks : full and half size
    Trainer ..> ImageStream : creates in run()
    LensParameters *-- "2" HostAdam
    ImageStream --> Scene
    Renderer ..> SplatStore : reads
    Densifier ..> SplatStore : edits
```

The image loss (`kernels/image_loss.cu`) and the splat update (`train/optimizer.cu`) are functions, not classes.
`src/d2m/gs/native_engine.py` writes the scene file, runs the `d2m` program and reads the model back.

### Server and renderer

```mermaid
classDiagram
    class JobOrchestrator {
        +enqueue(request) JobRecord
        +cancel(job_id)
        +resume(job_id)
        -_worker_loop()
        -_build_stage_command(...)
    }
    class JobStore {
        +save(job)
        +get(job_id)
        +update(job_id, mutator)
        +append_log(job_id, line)
        +import_existing_runs(runs_dir)
    }
    class JobRecord {
        job_id
        status
        progress_pct
        metrics
    }
    class JobCreateRequest {
        dataset_name
        slice_start_s, slice_end_s
        tier
    }
    class StageCheckpoint {
        name
        status
        elapsed_s
        error
    }
    class ViewerSessionManager {
        active_job_id
        +render_async(job_id, scene, path, request)
        +release(job_id)
    }
    class FoveatedRenderSession {
        +from_paths(scene, path)
        +render_frame(viewmat, width, height)
        +render_at_time(t)
        +close()
    }
    class FoveatedRenderer {
        mode
        +render(viewmat, width, height)
    }
    class GPUSceneBuffer {
        +from_ply(path)
        +from_splat(path)
        +release()
    }
    class TrajectoryPlayer {
        +from_path_json(path)
        +pose_at(t)
    }
    class DirectionalSkybox {
        +from_npz(path)
    }
    JobOrchestrator --> JobStore
    JobStore "1" o-- "*" JobRecord
    JobRecord *-- "0..1" JobCreateRequest
    JobRecord *-- "*" StageCheckpoint
    ViewerSessionManager o-- "0..1" FoveatedRenderSession
    FoveatedRenderSession *-- FoveatedRenderer
    FoveatedRenderSession --> GPUSceneBuffer
    FoveatedRenderSession --> "0..1" TrajectoryPlayer
    FoveatedRenderer --> GPUSceneBuffer
    FoveatedRenderer --> "0..1" DirectionalSkybox
    JobOrchestrator ..> ViewerSessionManager : frees the GPU before a job
```

### Simulator

```mermaid
classDiagram
    class ViewerPage {
        simulation loop
    }
    class InputManager {
        +poll(dt) PolledInput
        +rumble(intensity, ms)
    }
    class FlightPhysicsEngine {
        +step(input, dt, resolver, clearance) SimState
        +setMode(mode)
        +triggerRTH()
    }
    class CollisionWorld {
        +fromCompressed(...)
        +resolveSphere(p0, p1, v, r)
        +raycast(origin, dir)
        +probeSixDirections(pos, yaw)
    }
    class CourseEngine {
        +step(p0, p1, hit, dt) CourseProgress
        +getActiveGate()
    }
    class RaceManager {
        +startRace(course)
        +step(...) RaceSnapshot
        +getRecordedGhost()
    }
    class ViewerWsClient {
        +connect()
        +requestFrame(request)
        +release()
    }
    class SimOverlay3D {
        +updateOccluders(world, position)
        +updateGates(...)
        +render()
    }
    class TrajectoryController {
        +poseAt(t, mode)
        +stepTime(t, dt)
    }
    class StreetViewModal {
        real photo beside the model
    }
    class Pano360Viewer {
        +loadDualFisheye(...)
        +setLook(look)
    }
    class CompareSync {
        +request(view)
        +close()
    }
    ViewerPage --> InputManager
    ViewerPage --> FlightPhysicsEngine
    ViewerPage --> CollisionWorld
    ViewerPage --> CourseEngine
    ViewerPage --> RaceManager
    ViewerPage --> ViewerWsClient
    ViewerPage --> SimOverlay3D
    ViewerPage --> TrajectoryController
    ViewerPage --> StreetViewModal
    StreetViewModal --> Pano360Viewer
    StreetViewModal --> CompareSync
    FlightPhysicsEngine ..> CollisionWorld : through a resolver callback
    SimOverlay3D ..> CollisionWorld : hides gates behind walls
```

## Sequence diagrams

### Reconstruction from the command line

```mermaid
sequenceDiagram
    actor U as User
    participant E as osv-extract
    participant P as d2m-pose
    participant T as d2m-train
    participant N as d2m.exe (C++/CUDA)
    participant C as d2m-collision
    U->>E: recording, start and end time
    E->>E: decode telemetry, choose keyframes, save images
    E-->>U: manifest.json
    U->>P: manifest.json
    P->>P: SIFT features, matching, bundle adjustment, rolling shutter
    P-->>U: poses.json, landmarks, drone mask
    U->>T: manifest, poses, --engine native
    T->>T: cut each keyframe into 10 flat images
    T->>N: native_scene.bin and settings
    loop every 500 steps
        N-->>T: progress line (loss, splats, memory)
    end
    N-->>T: native_model.bin
    T->>T: score the images held out from training
    T-->>U: splat.ply, scene_bundle.json, train_summary.json
    U->>C: run folder
    C-->>U: collision_grid.bin
```

### One training step in the native engine

```mermaid
sequenceDiagram
    participant I as ImageStream
    participant T as Trainer
    participant L as LensParameters
    participant R as Renderer
    participant K as Image loss
    participant O as update_splats
    participant D as Densifier
    par in the background
        I->>I: threads load the next images into pinned memory
    end
    T->>L: camera(view)
    L-->>T: camera with the learned pose correction
    T->>I: next()
    I-->>T: target image on the GPU
    T->>R: render(splats, camera)
    R-->>T: colour and alpha
    T->>L: gradients of the previous step
    T->>K: exposure-corrected colour, target, mask
    K-->>T: loss and its gradient per pixel
    T->>R: backward(gradient)
    R-->>T: gradient per visible splat
    T->>O: Adam step on the splats in view
    opt every 100 steps, first 65% of the run
        T->>D: clear_near_cameras, then refine
        D-->>T: faded splats moved, new ones added
    end
    opt once, before the polish
        T->>D: prune splats that contribute nothing
    end
```

The lens gradients arrive one step late on purpose. Reading them immediately would make the processor wait for
the GPU in every step.

### A job from the website

```mermaid
sequenceDiagram
    actor U as User
    participant W as Website
    participant A as FastAPI
    participant O as JobOrchestrator
    participant V as ViewerSessionManager
    participant S as Stage subprocess
    U->>W: choose a recording, time range and quality
    W->>A: POST /api/jobs
    A->>O: enqueue(request)
    A-->>W: job id
    W->>A: WebSocket /api/jobs/{id}/stream
    O->>V: release_all()
    Note over O,V: one GPU owner at a time
    loop extract, depth, pose, train, blind spots, render test
        alt the stage is done or not needed
            O->>O: skip
        else
            O->>S: start the stage's command
            S-->>O: output lines, exit code
            O->>O: save the checkpoint
            A-->>W: progress, log lines, GPU memory
        end
    end
    A-->>W: finished
    W->>A: open the viewer
```

A failed or cancelled job resumes from its last completed stage. The website offers the native
engine when it is built and Spirula on every suitable computer. After the last stage the server also removes the haze of the model (not of a Spirula one, which stays as Spirula made it) and builds the collision grid, the reliability map, the floor plan, the re-flight plan and a video; if any of them fails, the scene stays usable.

### One frame in the simulator

```mermaid
sequenceDiagram
    participant I as InputManager
    participant P as ViewerPage loop
    participant F as FlightPhysicsEngine
    participant C as CollisionWorld
    participant G as CourseEngine, RaceManager
    participant W as ViewerWsClient
    participant S as Server (GPU)
    P->>I: poll(dt)
    I-->>P: sticks and buttons
    P->>C: raycast down
    C-->>P: height above ground
    P->>F: step(input, dt, resolver, height)
    F->>C: resolveSphere(from, to, velocity)
    C-->>F: position after sliding along walls
    F-->>P: new state
    P->>G: step(from, to, hit, dt)
    G-->>P: gate progress, race time
    P->>W: requestFrame(camera)
    alt a frame is still on its way
        W->>W: keep only the newest request
    else
        W->>S: camera over the WebSocket
        S-->>W: frame details, then a JPEG
        W-->>P: draw it, with gates and HUD on top
    end
```

Physics runs in the browser at screen rate and never waits for the server, so a slow frame affects the picture but
not the controls.

## Design decisions

| Decision | Reason | Price |
|---|---|---|
| Files between stages, each stage its own process | A stage can be rerun, replaced or measured alone, and the GPU is really empty between stages | Some time spent on reading and writing |
| Use both fisheye lenses, unstitched | Stitching bends the image where the lenses meet, which breaks the geometry | Our own lens model and calibration |
| Ten flat crops from each keyframe | The renderer needs only a simple pinhole camera | Pixels near crop borders are seen more than once |
| Python stays the reference for the C++ engine | Tests compare results number by number, so an optimisation cannot silently change the result | Two implementations to maintain |
| Render on the server, simulate in the browser | Models of a million splats run on the GPU, with instant controls | The website needs a computer with an NVIDIA GPU behind it |
| Voxel grid for collisions | Constant-time lookup, small file, independent of the splats | Walls are accurate only to about 20 cm |
| TSDF + ESDF + Surface Nets physics proxy | Multi-view ray carving pushes hallway air strictly positive (erasing mid-air floaters), `int8` ESDF provides smooth trilinear sliding gradients, and pure-NumPy Surface Nets avoids heavy C++ deps while feeding strictly depth-occluded outlines (zero X-Ray) | First-time build takes ~30–90 s on GPU (or CPU fallback without NVIDIA) |
| Hardened OBB gates (`hitboxes.json`) | Path clearance, ESDF free-space purity, solidity (`>= 0.28`), and size cap (`<= 3.5 m`) prevent hollow L-shaped hallway walls from becoming giant boxes | Very large monolithic structures live in `tsdf_mesh.bin` rather than obstacle OBBs |
| Spirula Studio runs as its own program | It works on every graphics card, and its GPL-3.0 code stays out of ours | We depend on its releases; a new one needs a test run |
| Without NVIDIA the browser draws the scene | The server draws with CUDA; WebGL works everywhere (`browserRenderer.ts` answers the same requests as `ViewerWsClient`), and V4 simulator tools (Minimap, Crash Counter, Occluded Hitboxes, 3D Hologram, CPU TSDF/ESDF) remain active | The whole model is loaded into the browser, and focus modes, reliability colours, floor plan PNG and video require NVIDIA |
| One GPU owner at a time | Laptop GPUs with 6-8 GB cannot train and render together | The viewer closes while a job runs |

Older planning documents, including the original [architecture specification](ARCHITECTURE_SPEC.md), are listed
in the [documentation index](README.md).
