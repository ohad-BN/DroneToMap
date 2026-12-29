/** Keeps the real 360° photo and the 3DGS render of the compare view on the same view direction. */

import type { ViewerRenderRequest } from "../api/types";
import { viewmatFromFreeCamera, type Vec3 } from "./cameraMath";
import type { PanoLook } from "./pano360";

const MAX_RENDER_WIDTH = 1920;

/** The render request that matches what the pano camera shows from `pos` in a pane of the given size. */
export function compareRenderRequest(
  look: PanoLook,
  pos: Vec3,
  paneWidth: number,
  paneHeight: number
): ViewerRenderRequest {
  const paneW = Math.max(paneWidth, 1);
  const paneH = Math.max(paneHeight, 1);
  const scale = Math.min(1, MAX_RENDER_WIDTH / paneW);
  // The pano's field of view is vertical (three.js); the server's is horizontal.
  const halfV = (look.fovDeg * Math.PI) / 360;
  const fovDeg = (Math.atan(Math.tan(halfV) * (paneW / paneH)) * 360) / Math.PI;
  return {
    viewmat: viewmatFromFreeCamera({ pos, yaw: look.yaw, pitch: look.pitch }),
    camera_mode: "free",
    width: Math.max(64, Math.round(paneW * scale)),
    height: Math.max(64, Math.round(paneH * scale)),
    fov_deg: Math.min(fovDeg, 159),
    mode: "off",
    quality: 90,
  };
}

/**
 * Renders one view at a time and always continues with the newest one asked for. `show` gets a view together
 * with its render, so the caller can turn both images in the same moment.
 */
export class CompareSync<View, Image> {
  private queued: View | null = null;
  private busy = false;
  private closed = false;

  constructor(
    private readonly render: (view: View) => Promise<Image>,
    private readonly show: (view: View, image: Image) => void,
    private readonly fail: (view: View, error: unknown) => void
  ) {}

  request(view: View): void {
    if (this.closed) return;
    this.queued = view;
    if (!this.busy) void this.run();
  }

  close(): void {
    this.closed = true;
    this.queued = null;
  }

  private async run(): Promise<void> {
    this.busy = true;
    while (this.queued !== null) {
      const view = this.queued;
      this.queued = null;
      try {
        const image = await this.render(view);
        if (!this.closed) this.show(view, image);
      } catch (error) {
        if (!this.closed) this.fail(view, error);
      }
    }
    this.busy = false;
  }
}
