import { act, renderHook } from "@testing-library/react";
import type { ReactNode } from "react";
import { expect, it, vi } from "vitest";
import { ToastProvider } from "../../components/ToastProvider";
import { createSimState, FlightPhysicsEngine } from "../flightPhysics";
import { useCourse } from "../useCourse";

it("builds a course ring by ring, and races only with two", () => {
  const simEngineRef = { current: new FlightPhysicsEngine(createSimState([0, 0, 2], 0, "N")) };
  const onRaceStart = vi.fn();
  const { result } = renderHook(
    () => useCourse({ jobId: "a", simEngineRef, trajRef: { current: null }, collisionWorldRef: { current: null }, onRaceStart }),
    { wrapper: ({ children }: { children: ReactNode }) => <ToastProvider>{children}</ToastProvider> }
  );
  act(() => result.current.toggleBuilder());
  expect(result.current.building && result.current.active).toBe(true);
  act(() => result.current.placeAhead());
  act(() => result.current.startRace());
  expect(onRaceStart).not.toHaveBeenCalled();

  simEngineRef.current.resetToPose([0, 6, 2], 0);
  act(() => result.current.placeAhead());
  expect(result.current.data?.gates).toHaveLength(2);
  expect(result.current.selectedIdx).toBe(1);
  act(() => result.current.startRace());
  expect(onRaceStart).toHaveBeenCalledTimes(1);
  expect(result.current.building).toBe(false);

  act(() => result.current.undo());
  expect(result.current.data?.gates).toHaveLength(1);
  act(() => result.current.leave());
  expect(result.current.active).toBe(false);
});
