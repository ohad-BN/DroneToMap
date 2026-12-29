import { Trash2 } from "lucide-react";
import { useState } from "react";
import type { SceneNote } from "../api/types";
import { pinholeIntrinsics, projectCameraPoint, vecNorm, worldToCamera, type Mat4, type Vec3 } from "../viewer/cameraMath";

export interface NotesPanelProps {
  notes: SceneNote[];
  draft: Vec3 | null; // where the note being written will be pinned
  viewmat: Mat4 | null;
  width: number; // size of the rendered image, which is stretched over the window
  height: number;
  fovDeg: number;
  onSave: (text: string) => void;
  onCancel: () => void;
  onDelete: (id: string) => void;
}

export function NotesPanel({ notes, draft, viewmat, width, height, fovDeg, onSave, onCancel, onDelete }: NotesPanelProps) {
  const [text, setText] = useState("");
  const intr = pinholeIntrinsics(width, height, fovDeg);
  const place = (pos: Vec3) => {
    if (!viewmat) return null;
    const cam = worldToCamera(pos, viewmat);
    const p = projectCameraPoint(cam, intr);
    const inside = p.visible && p.x >= 0 && p.x <= width && p.y >= 0 && p.y <= height;
    return inside ? { left: `${(100 * p.x) / width}%`, top: `${(100 * p.y) / height}%`, distance: vecNorm(cam) } : null;
  };
  const submit = (ev: React.FormEvent) => {
    ev.preventDefault();
    if (!text.trim()) return;
    onSave(text.trim());
    setText("");
  };
  const draftAt = draft && place(draft);

  return (
    <>
      <div className="pointer-events-none fixed inset-0 z-10">
        {notes.map((note, i) => {
          const at = place(note.pos);
          return (
            at && (
              <div key={note.id} data-testid="note-pin" className="absolute flex items-start gap-1.5" style={{ left: at.left, top: at.top }}>
                <span className="-ml-2.5 -mt-2.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-[#f2c230] text-[10px] font-bold text-[#14120c]">
                  {i + 1}
                </span>
                {at.distance < 8 && (
                  <span dir="auto" className="glass-pill max-w-[200px] truncate rounded-md px-2 py-0.5 text-[11px] text-[#f1efe9]">
                    {note.text}
                  </span>
                )}
              </div>
            )
          );
        })}
        {draftAt && (
          <span
            className="absolute -ml-2 -mt-2 h-4 w-4 rounded-full border-2 border-[#f2c230]"
            style={{ left: draftAt.left, top: draftAt.top }}
          />
        )}
      </div>

      <section aria-label="Notes" className="glass-panel fixed left-4 top-20 z-30 w-64 rounded-xl p-3 text-xs text-[#f1efe9]">
        {draft ? (
          <form onSubmit={submit} className="space-y-2">
            <textarea
              autoFocus
              dir="auto"
              rows={3}
              maxLength={500}
              value={text}
              onChange={(e) => setText(e.target.value)}
              aria-label="Note text"
              className="accent-ring w-full resize-none rounded-lg border border-white/10 bg-[#0e1014] p-2"
            />
            <div className="flex gap-2">
              <button type="submit" disabled={!text.trim()} className="rounded-lg bg-[#f2c230] px-3 py-1 font-semibold text-[#14120c] disabled:opacity-40">
                Save
              </button>
              <button type="button" onClick={onCancel} className="rounded-lg border border-white/10 px-3 py-1">
                Cancel
              </button>
            </div>
          </form>
        ) : (
          <p className="text-[#cbd5e1]">Click a point in the scene to add a note.</p>
        )}
        {notes.length > 0 && (
          <ol className="mt-2 max-h-60 space-y-1 overflow-y-auto border-t border-white/10 pt-2">
            {notes.map((note, i) => (
              <li key={note.id} className="flex items-start gap-2">
                <span className="mono-num text-[#f2c230]">{i + 1}</span>
                <span dir="auto" className="min-w-0 flex-1 break-words">
                  {note.text}
                </span>
                <button type="button" onClick={() => onDelete(note.id)} aria-label={`Delete note ${i + 1}`} className="text-[#9aa0a8] hover:text-rose-300">
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </li>
            ))}
          </ol>
        )}
      </section>
    </>
  );
}
