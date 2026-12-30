import { fireEvent, renderHook } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { useKeyboard } from "../useKeyboard";

it("calls the newest handler, and none while typing", () => {
  const first = vi.fn();
  const second = vi.fn();
  const rest = { onUp: vi.fn(), onBlur: vi.fn() };
  const { rerender, unmount } = renderHook(({ onDown }) => useKeyboard({ onDown, ...rest }), { initialProps: { onDown: first } });
  rerender({ onDown: second });
  fireEvent.keyDown(window, { code: "KeyP" });
  expect(first).not.toHaveBeenCalled();
  expect(second).toHaveBeenCalledTimes(1);

  const input = document.body.appendChild(document.createElement("input"));
  fireEvent.keyDown(input, { code: "KeyP" });
  expect(second).toHaveBeenCalledTimes(1);
  input.remove();

  unmount();
  fireEvent.keyDown(window, { code: "KeyP" });
  expect(second).toHaveBeenCalledTimes(1);
});
