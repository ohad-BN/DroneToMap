import { useCallback, useEffect, useRef, useState, type MutableRefObject } from "react";
import { getViewerCourse, putViewerCourse } from "../api/client";
import type { CourseAssetType, CourseFile, CoursePreset } from "../api/types";
import { useToast } from "../components/ToastProvider";
import type { CollisionWorld } from "./collisionWorld";
import { createEmptyCustomCourse, deleteGate, placeAssetAtDrone, resizeGate, rotateGateYaw } from "./courseBuilder";
import { CourseEngine, type CourseProgress } from "./courseEngine";
import type { FlightPhysicsEngine } from "./flightPhysics";
import { RaceManager, type RaceSnapshot } from "./raceManager";
import { sampleRacingSpline, type RacingSplinePoint } from "./racingLine";
import type { TrajectoryController } from "./trajectory";

const GATE_RADIUS_M = 1.35;
const PLACE_AHEAD_M = 2;

interface CourseInputs {
  jobId: string | undefined;
  simEngineRef: MutableRefObject<FlightPhysicsEngine>;
  trajRef: MutableRefObject<TrajectoryController | null>;
  collisionWorldRef: MutableRefObject<CollisionWorld | null>;
  /** The drone was moved to the start: forget the previous flight. */
  onRaceStart: () => void;
}

/** Race courses: loading, building, saving and racing. Off until the pilot asks for one. */
export function useCourse({ jobId, simEngineRef, trajRef, collisionWorldRef, onRaceStart }: CourseInputs) {
  const toast = useToast();
  const [preset, setPreset] = useState<CoursePreset>("custom");
  const [active, setActive] = useState(false);
  const [data, setData] = useState<CourseFile | null>(null);
  const [progress, setProgress] = useState<CourseProgress | null>(null);
  const [spline, setSpline] = useState<RacingSplinePoint[]>([]);
  const [building, setBuilding] = useState(false);
  const [asset, setAsset] = useState<CourseAssetType>("yellow_ring");
  const [selectedIdx, setSelectedIdx] = useState(-1);
  const [saving, setSaving] = useState(false);
  const [race, setRace] = useState<RaceSnapshot | null>(null);

  const engineRef = useRef<CourseEngine | null>(null);
  const raceManagerRef = useRef<RaceManager>(new RaceManager());
  // For the animation loop
  const nowRef = useRef({ active, data, progress, spline, building, selectedIdx, race });
  nowRef.current = { active, data, progress, spline, building, selectedIdx, race };

  useEffect(() => {
    if (!data || !active) {
      setSpline([]);
      engineRef.current = null;
      setProgress(null);
      return;
    }
    setSpline(sampleRacingSpline(data.gates, 14));
    const engine = new CourseEngine(data);
    engineRef.current = engine;
    const pos = simEngineRef.current.getState().pos;
    setProgress(engine.step(pos, pos, false, 0));
  }, [data, active, simEngineRef]);

  const load = useCallback(
    async (wanted: CoursePreset) => {
      if (!jobId) return;
      try {
        const course = await getViewerCourse(jobId, wanted);
        setPreset(wanted);
        setData(course);
        setActive(true);
        setSelectedIdx(course.gates.length - 1);
      } catch (err) {
        toast.push("error", "Course unavailable", err instanceof Error ? err.message : "No saved course found.");
      }
    },
    [jobId, toast]
  );

  const startRace = useCallback(() => {
    const course = nowRef.current.data;
    if (!course || course.gates.length < 2) {
      toast.push("info", "Add rings first", "Place at least 2 yellow rings before starting a race.");
      return;
    }
    setBuilding(false);
    setActive(true);
    const { pos: gate, normal } = course.gates[0];
    let spawn: [number, number, number] = [gate[0] - normal[0] * 1.5, gate[1] - normal[1] * 1.5, gate[2]];
    // Better: a point the drone really flew through, 1 to 3 m before the start
    const route = trajRef.current?.getRoutePoints() ?? [];
    for (let i = route.length - 1; i >= 0; i--) {
      const p = route[i];
      const [dx, dy, dz] = [p[0] - gate[0], p[1] - gate[1], p[2] - gate[2]];
      const d = Math.hypot(dx, dy, dz);
      if (dx * normal[0] + dy * normal[1] + dz * normal[2] < -0.5 && d >= 1.0 && d <= 3.0) {
        spawn = [p[0], p[1], p[2]];
        break;
      }
    }
    const world = collisionWorldRef.current;
    if (world) spawn = world.resolveSphere(gate, spawn, [0, 0, 0], 0.45).pos;
    simEngineRef.current.resetToPose(spawn, Math.atan2(normal[0], normal[1]));
    engineRef.current?.reset();
    raceManagerRef.current.startRace(course, 4.5);
    onRaceStart();
  }, [toast, trajRef, collisionWorldRef, simEngineRef, onRaceStart]);

  const save = useCallback(async () => {
    const course = nowRef.current.data;
    if (!jobId || !course) return;
    setSaving(true);
    try {
      const saved = await putViewerCourse(jobId, course);
      setData(saved);
      toast.push("success", "Course saved", `${saved.gates.length} rings`);
    } catch (err) {
      toast.push("error", "The course was not saved", err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }, [jobId, toast]);

  const keepBest = (timeS: number | null) => {
    const course = nowRef.current.data;
    if (!course || !jobId) return;
    const updated: CourseFile = { ...course, best_time_s: timeS, ghost_samples: raceManagerRef.current.getRecordedGhost() };
    setData(updated);
    void putViewerCourse(jobId, updated).catch(() => {});
  };

  const placeAhead = () => {
    const st = simEngineRef.current.getState();
    const base = nowRef.current.data ?? createEmptyCustomCourse(jobId ?? "custom");
    const next = placeAssetAtDrone(base, st.pos, st.yaw, asset, GATE_RADIUS_M, PLACE_AHEAD_M);
    setData(next);
    setSelectedIdx(next.gates.length - 1);
    setActive(true);
  };

  const remove = (idx: number) => {
    const course = nowRef.current.data;
    if (!course || idx < 0 || course.gates.length === 0) return;
    const next = deleteGate(course, idx);
    setData(next);
    setSelectedIdx(Math.min(idx, next.gates.length - 1));
  };

  const toggleBuilder = () => {
    if (!building) {
      raceManagerRef.current.stop();
      setActive(true);
      if (!data) setData(createEmptyCustomCourse(jobId ?? "custom"));
    }
    setBuilding(!building);
  };

  return {
    preset,
    active,
    setActive,
    data,
    progress,
    setProgress,
    spline,
    building,
    setBuilding,
    asset,
    setAsset,
    selectedIdx,
    saving,
    race,
    setRace,
    engineRef,
    raceManagerRef,
    nowRef,
    load,
    startRace,
    save,
    keepBest,
    placeAhead,
    undo: () => remove((data?.gates.length ?? 0) - 1),
    deleteSelected: () => remove(selectedIdx),
    rotateSelected: (rad: number) => setData((prev) => (prev ? rotateGateYaw(prev, selectedIdx, rad) : prev)),
    resizeSelected: (m: number) => setData((prev) => (prev ? resizeGate(prev, selectedIdx, m) : prev)),
    clearGates: () => {
      setData(createEmptyCustomCourse(jobId ?? "custom"));
      setSelectedIdx(-1);
    },
    toggleBuilder,
    leave: () => {
      raceManagerRef.current.stop();
      setRace(null);
      setBuilding(false);
      setActive(false);
    },
  };
}
