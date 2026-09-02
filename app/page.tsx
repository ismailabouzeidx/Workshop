"use client";

import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { SceneViewport } from "../components/scene-viewport";

type ToolEvent = {
  id: string;
  tool: string;
  status: "queued" | "running" | "complete" | "error";
  summary: string;
  duration_ms?: number;
};

type SceneObject = {
  id: string;
  name: string;
  kind: "robot" | "primitive" | "stairs";
  position: number[];
  yaw_deg: number;
  color?: string | null;
  shape?: string | null;
  dimensions?: number[] | null;
  dynamic: boolean;
  details: Record<string, unknown>;
};

type SceneState = {
  backend: "mujoco" | "memory";
  available: boolean;
  viewer_running: boolean;
  playing: boolean;
  simulation_time_s: number;
  revision: number;
  objects: SceneObject[];
  last_error?: string | null;
};

type RolloutStats = {
  falls: number;
  mean_reward: number;
};

type Rollout = {
  id: string;
  environment_id: string;
  checkpoint_name: string;
  stats: RolloutStats;
};

type WorkshopState = {
  backend: string;
  agent_backend: string;
  agent_model?: string | null;
  agent_configured: boolean;
  simulation_status: string;
  latest_rollout?: Rollout | null;
  scene?: SceneState | null;
};

type ChatResponse = {
  message: string;
  tools: ToolEvent[];
  state?: WorkshopState;
};

type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  tools?: ToolEvent[];
};

const emptyScene: SceneState = {
  backend: "mujoco",
  available: false,
  viewer_running: false,
  playing: false,
  simulation_time_s: 0,
  revision: 0,
  objects: [],
};

const starterMessage: Message = {
  id: "welcome",
  role: "assistant",
  content:
    "Tell me what to build. I can spawn the Unitree G1, place obstacles, arrange a navigation environment, and control MuJoCo while you watch the scene here.",
};

const samplePrompts = [
  "Spawn a G1 at the origin",
  "Add eight large cubes around it for navigation",
  "Build a staircase in front of the robot",
];

const navItems = [
  ["⌁", "Overview"],
  ["◇", "Environment"],
  ["⌬", "Agent"],
  ["⌘", "Training"],
  ["↻", "Runs"],
  ["≡", "Logs"],
  ["□", "Files"],
];

function ToolTrace({ events }: { events: ToolEvent[] }) {
  const [expanded, setExpanded] = useState(false);
  if (!events.length) return null;
  const failed = events.some((event) => event.status === "error");
  return (
    <div className="tool-trace">
      <button type="button" onClick={() => setExpanded((value) => !value)} aria-expanded={expanded}>
        <span className={`trace-mark ${failed ? "failed" : ""}`}>⌁</span>
        <span>{events.length} scene action{events.length === 1 ? "" : "s"}</span>
        <span className="trace-result">{failed ? "Failed" : "Done"}</span>
        <span className={`trace-chevron ${expanded ? "open" : ""}`}>⌄</span>
      </button>
      {expanded ? (
        <div className="trace-list">
          {events.map((event) => (
            <div className="trace-row" key={event.id}>
              <span className={`trace-dot ${event.status}`} />
              <div><code>{event.tool}</code><p>{event.summary}</p></div>
              {event.duration_ms !== undefined ? <time>{event.duration_ms} ms</time> : null}
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}

function ActivityPanel({ events }: { events: ToolEvent[] }) {
  if (!events.length) {
    return <div className="activity-empty"><span>⌁</span><strong>No activity yet</strong><p>Scene actions will appear here as the agent works.</p></div>;
  }
  return (
    <div className="activity-feed">
      {events.map((event, index) => (
        <article key={`${event.id}-${index}`}>
          <span className={`activity-status ${event.status}`} />
          <div><code>{event.tool}</code><p>{event.summary}</p></div>
          <time>{event.duration_ms === undefined ? event.status : `${event.duration_ms} ms`}</time>
        </article>
      ))}
    </div>
  );
}

function ObjectChip({ object, selected, onSelect }: {
  object: SceneObject;
  selected: boolean;
  onSelect: () => void;
}) {
  return (
    <button className={`object-chip ${selected ? "selected" : ""}`} type="button" onClick={onSelect}>
      <span className={`object-symbol ${object.kind} ${object.color ?? ""}`}>{object.kind === "robot" ? "⌬" : object.kind === "stairs" ? "≋" : "◆"}</span>
      <span><strong>{object.name}</strong><small>{object.kind === "primitive" ? object.shape : object.kind}</small></span>
    </button>
  );
}

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([starterMessage]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [controlBusy, setControlBusy] = useState<string | null>(null);
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [assistantTab, setAssistantTab] = useState<"assistant" | "activity">("assistant");
  const [selectedObjectId, setSelectedObjectId] = useState<string | null>(null);
  const [state, setState] = useState<WorkshopState>({
    backend: "checking",
    agent_backend: "openai",
    agent_model: "gpt-5.6-luna",
    agent_configured: false,
    simulation_status: "idle",
    scene: emptyScene,
  });
  const endRef = useRef<HTMLDivElement>(null);
  const scene = state.scene ?? emptyScene;
  const selectedObject = scene.objects.find((object) => object.id === selectedObjectId) ?? null;
  const activity = useMemo(() => messages.flatMap((message) => message.tools ?? []), [messages]);

  useEffect(() => {
    let active = true;
    async function refresh() {
      try {
        const [stateResponse, sceneResponse] = await Promise.all([fetch("/api/state"), fetch("/api/scene")]);
        if (!stateResponse.ok || !sceneResponse.ok) throw new Error("Backend unavailable");
        const nextState = await stateResponse.json() as WorkshopState;
        const nextScene = await sceneResponse.json() as SceneState;
        if (active) {
          setState({ ...nextState, scene: nextScene });
          setApiOnline(true);
        }
      } catch {
        if (active) setApiOnline(false);
      }
    }
    void refresh();
    const timer = window.setInterval(refresh, 1000);
    return () => { active = false; window.clearInterval(timer); };
  }, []);

  useEffect(() => {
    if (selectedObjectId && !scene.objects.some((object) => object.id === selectedObjectId)) {
      setSelectedObjectId(null);
    }
  }, [scene.objects, selectedObjectId]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [messages, busy, assistantTab]);

  async function submit(event?: FormEvent) {
    event?.preventDefault();
    const prompt = input.trim();
    if (!prompt || busy) return;
    setAssistantTab("assistant");
    setMessages((current) => [...current, { id: crypto.randomUUID(), role: "user", content: prompt }]);
    setInput("");
    setBusy(true);
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: prompt }),
      });
      const payload = await response.json() as ChatResponse & { detail?: string };
      if (!response.ok) throw new Error(payload.detail || "Workshop could not complete that request.");
      setMessages((current) => [...current, {
        id: crypto.randomUUID(),
        role: "assistant",
        content: payload.message,
        tools: payload.tools,
      }]);
      if (payload.state) setState(payload.state);
      setApiOnline(true);
    } catch (error) {
      setMessages((current) => [...current, {
        id: crypto.randomUUID(),
        role: "assistant",
        content: error instanceof Error ? error.message : "Workshop is unavailable.",
      }]);
    } finally {
      setBusy(false);
    }
  }

  async function runSceneTool(tool: string, arguments_: Record<string, unknown> = {}) {
    setControlBusy(tool);
    try {
      const response = await fetch(`/api/tools/${tool}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ arguments: arguments_ }),
      });
      const payload = await response.json() as { detail?: string };
      if (!response.ok) throw new Error(payload.detail || `${tool} failed`);
      const sceneResponse = await fetch("/api/scene");
      const nextScene = await sceneResponse.json() as SceneState;
      setState((current) => ({ ...current, scene: nextScene }));
    } catch (error) {
      setMessages((current) => [...current, {
        id: crypto.randomUUID(),
        role: "assistant",
        content: error instanceof Error ? error.message : "Scene control failed.",
      }]);
      setAssistantTab("assistant");
    } finally {
      setControlBusy(null);
    }
  }

  const modelLabel = state.agent_model?.split("/").at(-1) ?? "LLM";
  const statusLabel = apiOnline === false ? "Offline" : apiOnline === null
    ? "Connecting" : state.agent_configured ? "Agent ready" : "LLM required";

  return (
    <main className="workshop-app">
      <header className="topbar">
        <div className="brand"><span className="logo-mark"><i /><i /><i /></span><strong>Workshop</strong></div>
        <div className="breadcrumb"><span>My Workspace</span><b>/</b><strong>Navigation Environment</strong><span className="crumb-chevron">⌄</span></div>
        <div className="topbar-actions">
          <span className={`connection-dot ${apiOnline === false ? "offline" : !state.agent_configured ? "warning" : ""}`} />
          <span className="connection-label">{statusLabel}</span>
          <button className={`run-button ${scene.playing ? "active" : ""}`} type="button" disabled={controlBusy !== null} onClick={() => void runSceneTool(scene.playing ? "pause_scene" : "play_scene")}>{scene.playing ? "Ⅱ Pause" : "▶ Run scene"}</button>
          <button className="settings-button" type="button" aria-label="Settings">⌘</button>
        </div>
      </header>

      <div className="app-grid">
        <nav className="sidebar" aria-label="Workspace navigation">
          <div className="sidebar-top">
            {navItems.map(([icon, label]) => (
              <button className={label === "Environment" ? "active" : ""} type="button" key={label}><span>{icon}</span>{label}</button>
            ))}
          </div>
          <button type="button"><span>⚙</span>Settings</button>
        </nav>

        <section className="scene-workspace" aria-label="MuJoCo scene workspace">
          <div className="scene-header">
            <div><span className="section-eyebrow">ENVIRONMENT</span><h1>Navigation scene</h1></div>
            <div className="scene-header-meta"><span>{scene.objects.length} OBJECTS</span><span>REV {scene.revision}</span><span>{scene.backend.toUpperCase()}</span></div>
          </div>

          <div className="viewport-wrap">
            <SceneViewport
              objects={scene.objects}
              playing={scene.playing}
              simulationTime={scene.simulation_time_s}
              selectedId={selectedObjectId}
              onSelect={setSelectedObjectId}
            />
            {selectedObject ? (
              <div className="selection-card">
                <span className="selection-icon">{selectedObject.kind === "robot" ? "⌬" : "◆"}</span>
                <div><strong>{selectedObject.name}</strong><small>{selectedObject.kind} · {selectedObject.dynamic ? "dynamic" : "static"}</small></div>
                <code>{selectedObject.position.map((value) => value.toFixed(2)).join("  ")}</code>
              </div>
            ) : null}
            <div className="playback-bar">
              <button type="button" aria-label={scene.playing ? "Pause" : "Play"} disabled={controlBusy !== null} onClick={() => void runSceneTool(scene.playing ? "pause_scene" : "play_scene")}>{scene.playing ? "Ⅱ" : "▶"}</button>
              <span className="speed-pill">1.0×</span>
              <button type="button" aria-label="Step simulation" title="Step 10 frames" disabled={controlBusy !== null} onClick={() => void runSceneTool("step_scene", { steps: 10 })}>▶│</button>
              <div className="timeline"><i style={{ width: `${Math.min(100, (scene.simulation_time_s % 10) * 10)}%` }} /><b style={{ left: `${Math.min(100, (scene.simulation_time_s % 10) * 10)}%` }} /></div>
              <button type="button" aria-label="Reset scene" title="Reset simulation" disabled={controlBusy !== null} onClick={() => void runSceneTool("reset_scene")}>↺</button>
              <code>t {scene.simulation_time_s.toFixed(3)}</code>
            </div>
          </div>

          <div className="scene-dashboard">
            <article><span>Objects</span><strong>{scene.objects.length}</strong><small>in scene</small></article>
            <article><span>Physics</span><strong className={scene.playing ? "metric-live" : ""}>{scene.playing ? "Live" : "Paused"}</strong><small>2 ms timestep</small></article>
            <article><span>Agent</span><strong>{state.agent_backend}</strong><small>{modelLabel}</small></article>
            <article><span>Scene rev</span><strong>{scene.revision}</strong><small>persistent world</small></article>
            <article><span>Render</span><strong>WebGL</strong><small>embedded viewer</small></article>
          </div>

          <div className="object-strip">
            <div className="object-strip-title"><span>SCENE OBJECTS</span><small>Click to focus selection</small></div>
            <div className="object-chips">
              {scene.objects.map((object) => <ObjectChip key={object.id} object={object} selected={object.id === selectedObjectId} onSelect={() => setSelectedObjectId(object.id)} />)}
              {!scene.objects.length ? <p>The world is empty. Ask the agent to spawn a G1 or obstacles.</p> : null}
            </div>
          </div>
        </section>

        <aside className="assistant-panel" aria-label="Workshop assistant">
          <div className="assistant-tabs">
            <button className={assistantTab === "assistant" ? "active" : ""} type="button" onClick={() => setAssistantTab("assistant")}>Assistant</button>
            <button className={assistantTab === "activity" ? "active" : ""} type="button" onClick={() => setAssistantTab("activity")}>Activity<span>{activity.length || ""}</span></button>
          </div>

          {assistantTab === "assistant" ? (
            <div className="conversation">
              {messages.map((message) => (
                <article className={`message ${message.role}`} key={message.id}>
                  {message.role === "assistant" ? <div className="assistant-avatar"><span className="mini-logo">W</span></div> : null}
                  <div className="message-content">
                    <div className="message-meta"><strong>{message.role === "assistant" ? "Workshop" : "You"}</strong><time>now</time></div>
                    <p>{message.content}</p>
                    {message.tools ? <ToolTrace events={message.tools} /> : null}
                  </div>
                </article>
              ))}
              {busy ? (
                <article className="message assistant">
                  <div className="assistant-avatar"><span className="mini-logo">W</span></div>
                  <div className="message-content"><div className="message-meta"><strong>Workshop</strong><span>deciding scene actions</span></div><div className="thinking"><i /><i /><i /></div></div>
                </article>
              ) : null}
              <div ref={endRef} />
            </div>
          ) : <ActivityPanel events={activity} />}

          <div className="assistant-composer-wrap">
            {messages.length === 1 ? <div className="prompt-chips">{samplePrompts.map((prompt) => <button key={prompt} type="button" onClick={() => { setInput(prompt); setAssistantTab("assistant"); }}>{prompt}</button>)}</div> : null}
            {apiOnline === true && !state.agent_configured ? <div className="config-warning">Configure an LLM provider and restart Workshop.</div> : null}
            <form className="assistant-composer" onSubmit={submit}>
              <textarea aria-label="Message Workshop" placeholder="Message Workshop…" value={input} rows={2} onChange={(event) => setInput(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void submit(); } }} />
              <button type="submit" disabled={!input.trim() || busy || !state.agent_configured} aria-label="Send message">↗</button>
            </form>
            <p>LLM-directed · bounded scene tools</p>
          </div>
        </aside>
      </div>
    </main>
  );
}
