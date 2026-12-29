import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import type { ReflightPlace } from "../../api/types";
import { ReflightPanel } from "../ReflightPanel";

const place: ReflightPlace = {
  pos: [1, 2, 3], look_at: [1, 3, 3], weak_cells: 8, reason: "blurred", advice: "closer", distance_m: 1.3, filmed_from_m: 2.4,
};

it("explains each place and goes there on a click", () => {
  const onGo = vi.fn();
  const slow: ReflightPlace = { ...place, pos: [5, 5, 1], advice: "slower" };
  render(<ReflightPanel places={[place, slow]} mapUrl="/map.png" onGo={onGo} />);
  expect(screen.getByText(/Fly slower here/)).toBeTruthy();
  expect(screen.getByRole("link", { name: /Map/ }).getAttribute("href")).toBe("/map.png");
  fireEvent.click(screen.getByText(/Filmed from 2.4 m; from here it is 1.3 m/));
  expect(onGo).toHaveBeenCalledWith(place);
});

it("says when there is nothing to improve", () => {
  render(<ReflightPanel places={[]} mapUrl={null} onGo={vi.fn()} />);
  expect(screen.getByText(/No weak part/)).toBeTruthy();
  expect(screen.queryByRole("link")).toBeNull();
});
