/**
 * Draws a scene on this computer's own graphics card, through the browser (WebGL2).
 *
 * The server draws with CUDA, which only NVIDIA cards have. Everywhere else this takes its place: it answers the
 * same requests as ViewerWsClient, so the rest of the viewer does not know the difference.
 */

import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import * as THREE from "three";
import { artifactUrl } from "../api/client";
import type { ViewerFrameMeta, ViewerRenderRequest } from "../api/types";
import type { Mat4 } from "./cameraMath";
import { verticalFovFromHorizontal } from "./simOverlay3d";

/** Place a three.js camera where an OpenCV world-to-camera matrix looks from. World coordinates stay as they are. */
export function applyViewmat(camera: THREE.PerspectiveCamera, m: Mat4, width: number, height: number, fovDeg: number): void {
  // The rows of an OpenCV rotation are right, down and forward; three.js wants right, up and backward.
  const basis = new THREE.Matrix4().makeBasis(
    new THREE.Vector3(m[0][0], m[0][1], m[0][2]),
    new THREE.Vector3(-m[1][0], -m[1][1], -m[1][2]),
    new THREE.Vector3(-m[2][0], -m[2][1], -m[2][2])
  );
  camera.quaternion.setFromRotationMatrix(basis);
  const at = (i: number) => -(m[0][i] * m[0][3] + m[1][i] * m[1][3] + m[2][i] * m[2][3]);
  camera.position.set(at(0), at(1), at(2));
  camera.aspect = width / height;
  camera.fov = verticalFovFromHorizontal(fovDeg, camera.aspect);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld(true);
}

export interface BrowserSceneEvents {
  onProgress?: (fraction: number | null) => void;
  /** The order of the splats was updated, so the last picture can be improved. */
  onDirty?: () => void;
}

/** One scene, loaded once and drawn from any viewpoint. */
export class BrowserScene {
  readonly canvas: HTMLCanvasElement;
  readonly ready: Promise<void>;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(70, 16 / 9, 0.05, 2000);
  private readonly mesh: SplatMesh;
  private readonly spark: SparkRenderer;

  constructor(url: string, events: BrowserSceneEvents = {}) {
    this.canvas = document.createElement("canvas");
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: false,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(1);
    this.renderer.setClearColor(0x000000, 1);
    // Models are trained with depth ordering and half a pixel of anti-aliasing.
    this.spark = new SparkRenderer({ renderer: this.renderer, sortRadial: false, blurAmount: 0.3, onDirty: events.onDirty });
    this.scene.add(this.spark);
    this.mesh = new SplatMesh({
      url,
      onProgress: (ev) => events.onProgress?.(ev.lengthComputable && ev.total > 0 ? ev.loaded / ev.total : null),
    });
    this.scene.add(this.mesh);
    this.ready = this.mesh.initialized.then(() => undefined);
  }

  draw(viewmat: Mat4, width: number, height: number, fovDeg: number): void {
    if (this.canvas.width !== width || this.canvas.height !== height) this.renderer.setSize(width, height, false);
    applyViewmat(this.camera, viewmat, width, height, fovDeg);
    this.renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    this.mesh.dispose();
    this.scene.clear();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
  }
}

export interface FrameClient {
  connect(): void;
  requestFrame(req: ViewerRenderRequest): void;
  release(): void;
}

export interface BrowserFrameCallbacks {
  onOpen?: () => void;
  onFrame: (picture: ImageBitmapSource, meta: ViewerFrameMeta, renderedReq?: ViewerRenderRequest | null) => void;
  onError?: (code: number, detail: string) => void;
  onProgress?: (fraction: number | null) => void;
  onClose?: () => void;
}

/** Turns a request into the camera it means; the server does this itself for path cameras. */
export type ViewmatOf = (req: ViewerRenderRequest) => Mat4 | null;

export class BrowserFrameClient implements FrameClient {
  private scene: BrowserScene | null = null;
  private ready = false;
  private released = false;
  private wanted: ViewerRenderRequest | null = null;
  private last: ViewerRenderRequest | null = null;
  private frameId = 0;
  private snapshots = 0;
  private onSorted: (() => void) | null = null;

  constructor(
    private readonly jobId: string,
    private readonly viewmatOf: ViewmatOf,
    private readonly callbacks: BrowserFrameCallbacks,
    private readonly makeScene: (url: string, events: BrowserSceneEvents) => BrowserScene = (url, events) => new BrowserScene(url, events)
  ) {}

  connect(): void {
    this.released = false;
    try {
      this.scene = this.makeScene(artifactUrl(this.jobId, "splat.ply"), {
        onProgress: this.callbacks.onProgress,
        onDirty: () => {
          this.onSorted?.();
          if (!this.snapshots && this.last && !this.wanted) this.requestFrame(this.last);
        },
      });
    } catch {
      this.callbacks.onError?.(500, "This browser cannot show 3D scenes: WebGL 2 is off or not supported. Try a current Chrome, Edge, Firefox or Safari.");
      this.callbacks.onClose?.();
      return;
    }
    this.scene.ready.then(
      () => {
        if (this.released) return;
        this.ready = true;
        this.callbacks.onOpen?.();
        this.schedule();
      },
      (err: unknown) => {
        if (this.released) return;
        this.callbacks.onError?.(500, `The scene could not be loaded: ${err instanceof Error ? err.message : String(err)}`);
        this.callbacks.onClose?.();
      }
    );
  }

  requestFrame(req: ViewerRenderRequest): void {
    if (this.released) return;
    this.wanted = req;
    this.schedule();
  }

  private schedule(): void {
    if (!this.ready || !this.wanted || this.frameId || this.snapshots) return;
    this.frameId = requestAnimationFrame(() => {
      this.frameId = 0;
      this.drawWanted();
    });
  }

  private drawWanted(): void {
    const req = this.wanted;
    this.wanted = null;
    if (!req || !this.scene || this.released) return;
    const viewmat = this.viewmatOf(req);
    if (!viewmat) return;
    this.last = req;
    const width = req.width ?? 1280;
    const height = req.height ?? 720;
    const start = performance.now();
    this.scene.draw(viewmat, width, height, req.fov_deg ?? 70);
    const ms = performance.now() - start;
    this.callbacks.onFrame(
      this.scene.canvas,
      {
        type: "frame",
        mode: "off",
        width,
        height,
        fmt: "jpeg",
        bytes_len: 0,
        gpu_ms: ms,
        encode_ms: 0,
        total_ms: ms,
        fps_gpu_est: ms > 0 ? 1000 / ms : 0,
        vram_mb: 0,
        camera_mode: req.camera_mode,
      },
      req
    );
  }

  /** The current view as a picture file. */
  async snapshot(req: ViewerRenderRequest): Promise<Blob> {
    const viewmat = this.viewmatOf(req);
    if (!this.scene || !this.ready || !viewmat) throw new Error("The scene is still loading.");
    const scene = this.scene;
    const draw = () => scene.draw(viewmat, req.width ?? 1280, req.height ?? 720, req.fov_deg ?? 70);
    this.snapshots++;
    try {
      // The splats are sorted for a new view in the background: draw again once the right order is in.
      draw();
      for (let i = 0; i < 3 && (await this.sorted(150)); i++) draw();
      if (this.released) throw new Error("The scene was closed.");
      return await new Promise<Blob>((resolve, reject) =>
        scene.canvas.toBlob(
          (blob) => (blob ? resolve(blob) : reject(new Error("The picture could not be saved."))),
          "image/jpeg",
          0.97
        )
      );
    } finally {
      this.snapshots--;
      this.schedule();
    }
  }

  /** True when a new order arrived within the given time. */
  private sorted(timeoutMs: number): Promise<boolean> {
    return new Promise((resolve) => {
      const done = (value: boolean) => {
        clearTimeout(timer);
        this.onSorted = null;
        resolve(value && !this.released);
      };
      const timer = setTimeout(() => done(false), timeoutMs);
      this.onSorted = () => done(true);
    });
  }

  release(): void {
    if (this.released) return;
    this.released = true;
    this.ready = false;
    if (this.frameId) cancelAnimationFrame(this.frameId);
    this.frameId = 0;
    this.wanted = this.last = null;
    this.scene?.dispose();
    this.scene = null;
  }
}
