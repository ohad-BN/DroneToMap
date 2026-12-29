import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { lookAtW2C, type Vec3 } from "../../viewer/cameraMath";
import { formatLength, measure, MeasureOverlay } from "../MeasureOverlay";

const show = (points: Array<[Vec3, number]>) =>
  render(
    <MeasureOverlay
      points={points.map(([pos, spreadM]) => ({ pos, spreadM }))}
      viewmat={lookAtW2C([0, 0, 0], [0, 5, 0])}
      width={1280}
      height={720}
      fovDeg={70}
    />
  );

describe("MeasureOverlay", () => {
  it("splits a line into floor distance and height", () => {
    expect(measure([0, 0, 0], [3, 4, 12])).toEqual({ total: 13, across: 5, height: 12 });
    expect([formatLength(0.904), formatLength(2.056)]).toEqual(["90 cm", "2.06 m"]);
  });

  it("draws both ends and the length", () => {
    const { container } = show([[[-1, 5, 0], 0], [[1, 5, 0], 0]]);
    expect(screen.getByRole("status")).toHaveTextContent("2.00 m");
    const [left, right] = Array.from(container.querySelectorAll("circle")).map((c) => parseFloat(c.getAttribute("cx")!));
    expect(left + right).toBeCloseTo(100);
    expect(right).toBeGreaterThan(left);
  });

  it("draws no line behind the camera and warns about an uncertain point", () => {
    const { container } = show([[[0, -5, 0], 0], [[1, -5, 0], 0.4]]);
    expect(container.querySelectorAll("circle, line")).toHaveLength(0);
    expect(screen.getByRole("status")).toHaveTextContent(/on an edge/);
  });
});
