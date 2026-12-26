import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import { BrowserRouter, Navigate, Route, Routes, useLocation, useParams } from "react-router-dom";
import { AppShell } from "./components/AppShell";
import { ToastProvider } from "./components/ToastProvider";

function PlaceholderView({ title, subtitle }: { title: string; subtitle: string }) {
  return (
    <motion.section
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -8 }}
      transition={{ duration: 0.22 }}
      className="glass-panel rounded-2xl p-8"
    >
      <h1 className="font-display text-3xl font-bold text-[#f1efe9]">{title}</h1>
      <p className="mt-2 max-w-xl text-sm text-[#9aa0a8]">{subtitle}</p>
    </motion.section>
  );
}

function JobDetailPlaceholder() {
  const { jobId } = useParams();
  return (
    <PlaceholderView
      title={`Job · ${jobId ?? "unknown"}`}
      subtitle="Live 6-stage telemetry, VRAM gauge, logs, and e6 comparison arrive in Phase M8.P3."
    />
  );
}

function ViewerPlaceholder() {
  const { jobId } = useParams();
  return (
    <div className="flex h-screen w-screen items-center justify-center bg-[#0e1014] p-6">
      <div className="glass-panel max-w-md rounded-2xl p-8 text-center">
        <h1 className="font-display text-2xl font-bold text-[#f1efe9]">
          6DOF Viewer · {jobId ?? "scene"}
        </h1>
        <p className="mt-2 text-sm text-[#9aa0a8]">
          Live CUDA foveated streaming, 3D route line, and playback dock arrive in Phase M8.P5.
        </p>
      </div>
    </div>
  );
}

function AnimatedRoutes() {
  const location = useLocation();
  const isViewer = location.pathname.startsWith("/viewer");

  const content = (
    <AnimatePresence mode="wait">
      <Routes location={location} key={location.pathname}>
        <Route
          path="/"
          element={
            <PlaceholderView
              title="Datasets & Upload"
              subtitle="Ready-to-fly hero cards, drag-and-drop .OSV upload, inspector & launcher arrive in Phase M8.P2."
            />
          }
        />
        <Route
          path="/jobs"
          element={
            <PlaceholderView
              title="Pipeline Jobs"
              subtitle="Job queue, live status filters, and WebSocket telemetry arrive in Phase M8.P3."
            />
          }
        />
        <Route path="/jobs/:jobId" element={<JobDetailPlaceholder />} />
        <Route path="/viewer/:jobId" element={<ViewerPlaceholder />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </AnimatePresence>
  );

  return isViewer ? content : <AppShell>{content}</AppShell>;
}

export function App() {
  return (
    <MotionConfig reducedMotion="user">
      <ToastProvider>
        <BrowserRouter>
          <AnimatedRoutes />
        </BrowserRouter>
      </ToastProvider>
    </MotionConfig>
  );
}

export default App;
