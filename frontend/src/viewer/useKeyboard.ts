import { useEffect, useRef } from "react";

interface KeyHandlers {
  onDown: (ev: KeyboardEvent) => void;
  onUp: (ev: KeyboardEvent) => void;
  /** The window lost the keyboard, so no key will report that it was released. */
  onBlur: () => void;
}

/** Keys pressed anywhere on the page, except while typing. The handlers may change on every render. */
export function useKeyboard(handlers: KeyHandlers): void {
  const latest = useRef(handlers);
  latest.current = handlers;
  useEffect(() => {
    const onDown = (ev: KeyboardEvent) => {
      const at = ev.target;
      if (at instanceof HTMLInputElement || at instanceof HTMLTextAreaElement || at instanceof HTMLSelectElement) return;
      latest.current.onDown(ev);
    };
    const onUp = (ev: KeyboardEvent) => latest.current.onUp(ev);
    const onBlur = () => latest.current.onBlur();
    window.addEventListener("keydown", onDown);
    window.addEventListener("keyup", onUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onDown);
      window.removeEventListener("keyup", onUp);
      window.removeEventListener("blur", onBlur);
    };
  }, []);
}
