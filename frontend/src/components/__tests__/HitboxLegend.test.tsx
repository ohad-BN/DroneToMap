import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { HitboxLegend } from "../HitboxLegend";

describe("HitboxLegend (M4.3)", () => {
  it("renders nothing when hidden", () => {
    render(
      <HitboxLegend
        visible={false}
        visibility={{ walls: true, floorCeil: false, boxes: true }}
        style="xray"
        scope="local"
        onVisibilityChange={vi.fn()}
        onStyleChange={vi.fn()}
        onScopeChange={vi.fn()}
      />
    );
    expect(screen.queryByLabelText("Hitbox visualization controls")).not.toBeInTheDocument();
  });

  it("toggles semantic layers, render styles, scope, and shows poly stats", () => {
    const onVis = vi.fn();
    const onStyle = vi.fn();
    const onScope = vi.fn();
    render(
      <HitboxLegend
        visible
        visibility={{ walls: true, floorCeil: false, boxes: true }}
        style="xray"
        scope="local"
        mergedTris={420}
        reductionPct={88.4}
        onVisibilityChange={onVis}
        onStyleChange={onStyle}
        onScopeChange={onScope}
      />
    );

    expect(screen.getByText("420 tris (88% ↓)")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Floor/Ceil" }));
    expect(onVis).toHaveBeenCalledWith({ walls: true, floorCeil: true, boxes: true });

    fireEvent.click(screen.getByRole("button", { name: "Edges" }));
    expect(onStyle).toHaveBeenCalledWith("edges");

    fireEvent.click(screen.getByRole("button", { name: "Local" }));
    expect(onScope).toHaveBeenCalledWith("full");
  });
});
