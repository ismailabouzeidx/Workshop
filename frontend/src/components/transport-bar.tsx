import {
  Clock3,
  Layers,
  LoaderCircle,
  Pause,
  Play,
  RotateCcw,
  SkipForward,
} from "lucide-react";
import type { Command, Snapshot } from "../simulation/types";

type Props = {
  snapshot: Snapshot | null;
  busy: Command | null;
  disabled: boolean;
  control: (command: Command) => Promise<void>;
};

export function TransportBar({ snapshot, busy, disabled, control }: Props) {
  const running = snapshot?.status === "running";
  const initializing = snapshot?.status === "initializing";
  const statusLabel = initializing
    ? "Preparing physics"
    : running
      ? "Running"
      : snapshot?.status === "error"
        ? "Needs attention"
        : "Paused";
  return (
    <div className="transport-bar">
      <div className="scene-title">
        <Layers size={15} />
        <span>Scene</span>
        <span className="scene-file">drop-test</span>
      </div>
      <div className="transport-controls" aria-label="Simulation controls">
        <button
          className={`play-button ${running ? "running" : ""}`}
          aria-label={running ? "Pause simulation" : "Play simulation"}
          title={running ? "Pause (Space)" : "Play (Space)"}
          disabled={disabled}
          onClick={() => void control(running ? "pause" : "play")}
        >
          {busy === "play" || initializing ? (
            <LoaderCircle size={15} className="spin" />
          ) : running ? (
            <Pause size={14} fill="currentColor" />
          ) : (
            <Play size={14} fill="currentColor" />
          )}
          <span>{initializing ? "Starting…" : running ? "Pause" : "Play"}</span>
        </button>
        <button
          className="icon-button"
          aria-label="Step simulation"
          title="Step one frame (.)"
          disabled={disabled || running}
          onClick={() => void control("step")}
        >
          <SkipForward size={17} />
        </button>
        <button
          className="icon-button"
          aria-label="Reset simulation"
          title="Reset (R)"
          disabled={disabled}
          onClick={() => void control("reset")}
        >
          <RotateCcw size={16} />
        </button>
        <span className="transport-divider" />
        <div className="sim-clock">
          <Clock3 size={13} />
          <code>
            {(snapshot?.time ?? 0).toFixed(3)}
            <span> s</span>
          </code>
        </div>
      </div>
      <div className={`simulation-status ${running ? "running" : ""}`}>
        <i />
        {statusLabel}
      </div>
    </div>
  );
}
