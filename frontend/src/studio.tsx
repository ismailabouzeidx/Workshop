import { useCallback, useEffect, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  CircleHelp,
  CirclePause,
  Cuboid,
  LoaderCircle,
  PanelRight,
  Play,
  Settings2,
  Terminal,
  X,
} from "lucide-react";
import { useSimulation } from "./simulation/use-simulation";
import type { Command } from "./simulation/types";
import { Inspector } from "./components/inspector";
import { SceneHierarchy } from "./components/scene-hierarchy";
import { TransportBar } from "./components/transport-bar";
import { SceneViewport } from "./viewport/scene-viewport";

export function Studio() {
  const { snapshot, connection, busy, error, command, logs } = useSimulation();
  const [selectedId, setSelectedId] = useState<string | null>("cube");
  const [helpOpen, setHelpOpen] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [consoleOpen, setConsoleOpen] = useState(true);
  const entities = snapshot?.entities ?? [];
  const selected = entities.find((entity) => entity.id === selectedId);
  const running = snapshot?.status === "running";
  const initializing = snapshot?.status === "initializing";
  const disabled =
    connection !== "online" || !snapshot || busy !== null || initializing;

  const control = useCallback(
    async (action: Command) => {
      if (disabled) return;
      await command(action);
    },
    [command, disabled],
  );

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.code === "Escape") {
        setHelpOpen(false);
        setInspectorOpen(false);
        return;
      }
      if (
        (event.target as HTMLElement).closest(
          "button, input, textarea, select",
        ) ||
        event.metaKey ||
        event.ctrlKey ||
        event.altKey ||
        event.repeat
      )
        return;
      if (event.code === "Space") {
        event.preventDefault();
        void control(running ? "pause" : "play");
      }
      if (event.code === "Period" && !running) void control("step");
      if (event.code === "KeyR") void control("reset");
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [control, running]);

  return (
    <main className="studio">
      <header className="app-header">
        <div className="brand">
          <div className="brand-mark">
            <Cuboid size={22} />
          </div>
          <strong>Workshop</strong>
          <span className="version">0.1</span>
        </div>
        <div className="breadcrumb">
          <span>Local workspace</span>
          <ChevronRight size={12} />
          <strong>Untitled scene</strong>
        </div>
        <div className="header-actions">
          <span className={`connection ${connection}`}>
            <i />
            {connection === "online"
              ? "Connected"
              : connection === "offline"
                ? "Reconnecting"
                : "Connecting"}
          </span>
          <span className="header-divider" />
          <button
            className="icon-button"
            aria-label="Keyboard shortcuts"
            title="Keyboard shortcuts"
            aria-expanded={helpOpen}
            onClick={() => setHelpOpen(!helpOpen)}
          >
            <CircleHelp size={17} />
          </button>
          <button
            className="icon-button mobile-inspector-toggle"
            aria-label="Toggle inspector"
            aria-expanded={inspectorOpen}
            onClick={() => setInspectorOpen(!inspectorOpen)}
          >
            <PanelRight size={17} />
          </button>
        </div>
      </header>

      <TransportBar
        snapshot={snapshot}
        busy={busy}
        disabled={disabled}
        control={control}
      />

      <div className="workspace">
        <SceneHierarchy
          entities={entities}
          selectedId={selectedId}
          onSelect={setSelectedId}
        />

        <section className="viewport-panel" aria-label="3D scene viewport">
          <SceneViewport
            entities={entities}
            selectedId={selectedId}
            onSelect={setSelectedId}
          />
          {error && (
            <div className="error-banner" role="alert">
              <CircleHelp size={16} />
              <div>
                <strong>Simulation needs attention</strong>
                <p>{error}</p>
              </div>
            </div>
          )}
          {!snapshot && (
            <div className="viewport-loading">
              <LoaderCircle size={20} className="spin" />
              <span>Connecting to your workspace…</span>
            </div>
          )}
          {snapshot?.steps === 0 && !initializing && !error && (
            <div className="scene-start-hint">
              <span className="start-hint-icon">
                <Play size={13} fill="currentColor" />
              </span>
              <div>
                <strong>Your scene is ready.</strong>
                <span>
                  Press Play or hit <kbd>Space</kbd> to start physics.
                </span>
              </div>
            </div>
          )}
          {initializing && (
            <div className="scene-start-hint">
              <LoaderCircle size={18} className="spin" />
              <div>
                <strong>Preparing mjlab</strong>
                <span>The first launch may compile physics kernels.</span>
              </div>
            </div>
          )}
          <div className="viewport-bottom-label">
            <span className={`live-indicator ${running ? "running" : ""}`} />
            {running ? "LIVE SIMULATION" : "SCENE VIEW"}
            <span className="view-unit">1 unit = 1 meter</span>
          </div>
        </section>

        <aside
          className={`inspector-panel ${inspectorOpen ? "open" : ""}`}
          aria-label="Object inspector"
        >
          <div className="panel-title">
            <span>Inspector</span>
            <button
              className="icon-button inspector-close"
              aria-label="Close inspector"
              onClick={() => setInspectorOpen(false)}
            >
              <X size={15} />
            </button>
            <Settings2 size={14} className="desktop-inspector-icon" />
          </div>
          <div className="inspector-content">
            <Inspector entity={selected} />
          </div>
          <div className="inspector-footer">
            <CirclePause size={13} />
            <span>
              {running
                ? "Properties update as physics runs."
                : "Select a body in the scene or hierarchy."}
            </span>
          </div>
        </aside>
      </div>

      <section
        className={`console-panel ${consoleOpen ? "expanded" : ""}`}
        aria-label="Simulation console"
      >
        <div className="console-heading">
          <button
            onClick={() => setConsoleOpen(!consoleOpen)}
            aria-expanded={consoleOpen}
          >
            <Terminal size={14} />
            Console<span>{logs.length}</span>
            <ChevronDown
              size={13}
              className={!consoleOpen ? "collapsed" : ""}
            />
          </button>
          <span>Session activity</span>
        </div>
        {consoleOpen && (
          <div className="console-entries" role="log">
            {logs.length ? (
              [...logs].reverse().map((entry) => (
                <div key={entry.id} className={entry.error ? "error" : ""}>
                  <code>{entry.time}</code>
                  <span className="log-level">
                    {entry.error ? "ERROR" : "INFO"}
                  </span>
                  <span>{entry.message}</span>
                </div>
              ))
            ) : (
              <div>
                <code>—</code>
                <span className="log-level">INFO</span>
                <span>Waiting for the simulation service.</span>
              </div>
            )}
          </div>
        )}
      </section>

      <footer className="status-bar">
        <div>
          <span className="engine-mark">mj</span>
          <span>mjlab</span>
          <span className="status-separator">/</span>
          <span>MuJoCo Warp</span>
        </div>
        <div>
          <span>{snapshot?.device ?? "—"}</span>
          <span className="footer-dot">·</span>
          <span>1 world</span>
          <span className="footer-dot">·</span>
          <span>240 Hz physics</span>
          <span className="footer-dot">·</span>
          <span>30 Hz stream</span>
        </div>
        <span className="step-counter">
          {snapshot?.steps.toLocaleString() ?? 0} steps
        </span>
      </footer>

      {helpOpen && (
        <div
          className="help-popover"
          role="dialog"
          aria-label="Keyboard shortcuts"
        >
          <div>
            <strong>Keyboard shortcuts</strong>
            <button
              className="icon-button"
              aria-label="Close shortcuts"
              onClick={() => setHelpOpen(false)}
            >
              <X size={15} />
            </button>
          </div>
          <p>
            <span>Play / pause</span>
            <kbd>Space</kbd>
          </p>
          <p>
            <span>Single step</span>
            <kbd>.</kbd>
          </p>
          <p>
            <span>Reset scene</span>
            <kbd>R</kbd>
          </p>
          <p>
            <span>Close panel</span>
            <kbd>Esc</kbd>
          </p>
        </div>
      )}
    </main>
  );
}
