import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { lookAtW2C, type Vec3 } from "../../viewer/cameraMath";
import { NotesPanel } from "../NotesPanel";

function show(draft: Vec3 | null) {
  const calls = { onSave: vi.fn(), onCancel: vi.fn(), onDelete: vi.fn() };
  render(
    <NotesPanel
      notes={[
        { id: "near", pos: [0, 5, 0], text: "crack" },
        { id: "far", pos: [0, 50, 0], text: "distant" },
        { id: "behind", pos: [0, -5, 0], text: "behind" },
      ]}
      draft={draft}
      viewmat={lookAtW2C([0, 0, 0], [0, 5, 0])}
      width={1280}
      height={720}
      fovDeg={70}
      {...calls}
    />
  );
  return calls;
}

describe("NotesPanel", () => {
  it("pins what is in view, with text only on near notes", () => {
    show(null);
    const pins = screen.getAllByTestId("note-pin");
    expect(pins.map((p) => p.textContent)).toEqual(["1crack", "2"]);
    expect(pins[0].style.left).toBe("50%");
    expect(screen.getAllByRole("listitem")).toHaveLength(3);
  });

  it("saves trimmed text, and not an empty note", () => {
    const { onSave } = show([1, 5, 0]);
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Note text"), { target: { value: "  check this  " } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(onSave).toHaveBeenCalledWith("check this");
  });

  it("deletes the note whose button was pressed", () => {
    const { onDelete } = show(null);
    fireEvent.click(screen.getByRole("button", { name: "Delete note 2" }));
    expect(onDelete).toHaveBeenCalledWith("far");
  });
});
