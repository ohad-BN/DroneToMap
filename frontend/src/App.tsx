import { AnimatePresence, MotionConfig } from "framer-motion";
import { BrowserRouter, Navigate, Route, Routes, useLocation, useParams } from "react-router-dom";
import { AppShell } from "./components/AppShell";
import { ToastProvider } from "./components/ToastProvider";
import { DatasetsPage } from "./pages/DatasetsPage";
import { JobDetailPage } from "./pages/JobDetailPage";
import { JobsPage } from "./pages/JobsPage";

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
        <Route path="/" element={<DatasetsPage />} />
        <Route path="/jobs" element={<JobsPage />} />
        <Route path="/jobs/:jobId" element={<JobDetailPage />} />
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
