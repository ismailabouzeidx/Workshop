"use client";

import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import Image from "next/image";
import { SceneViewport, ViewportObject } from "../components/scene-viewport";

type ToolEvent = {
  id: string;
  tool: string;
  status: "queued" | "running" | "complete" | "error";
  summary: string;
  duration_ms?: number;
};

type MjlabTaskInfo = {
  id: string;
  label: string;
  category: string;
  terrain: string;
  robot: string;
  family: string;
  backend: string;
  episode_length_s: number;
  physics_dt_s: number;
  decimation: number;
  policy_hz: number;
  managers: Record<string, string[]>;
  experiment_name: string;
  default_max_iterations: number;
  default_num_steps_per_env: number;
  save_interval: number;
  training_supported: boolean;
};

type TrainingDraft = {
  num_envs: number;
  max_iterations: number;
  learning_rate: number;
  seed: number;
  video: boolean;
  run_name: string;
  status: "draft" | "validated";
};

type TrainingReadiness = {
  ready: boolean;
  task_id: string;
  command: string;
  checks: string[];
  warnings: string[];
};

type MjlabWorkspace = {
  task: MjlabTaskInfo | null;
  training: TrainingDraft;
  readiness: TrainingReadiness | null;
};

type RolloutStats = {
  falls: number;
  mean_reward: number;
  velocity_tracking_error_mps: number;
  survived_s: number;
};

type Rollout = {
  id: string;
  environment_id: string;
  checkpoint_name: string;
  stats: RolloutStats;
  video_url?: string | null;
};

type WorkshopState = {
  backend: string;
  mjlab_available: boolean;
  workspace_mode: "mjlab";
  agent_backend: string;
  agent_model?: string | null;
  agent_configured: boolean;
  checkpoint_name?: string | null;
  simulation_status: string;
  latest_rollout?: Rollout | null;
  workspace: MjlabWorkspace;
};

type ChatResponse = {
  message: string;
  tools: ToolEvent[];
  state?: WorkshopState;
};

type ToolResponse<T> = {
  result: T;
  event: ToolEvent;
};

type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  tools?: ToolEvent[];
};

type WorkspaceView = "environment" | "training" | "runs";

const initialTraining: TrainingDraft = {
  num_envs: 4096,
  max_iterations: 30000,
  learning_rate: 0.001,
  seed: 42,
  video: true,
  run_name: "workshop",
  status: "draft",
};

const emptyState: WorkshopState = {
  backend: "checking",
  mjlab_available: false,
  workspace_mode: "mjlab",
  agent_backend: "local",
  agent_configured: false,
  simulation_status: "idle",
  workspace: { task: null, training: initialTraining, readiness: null },
};

const starterMessage: Message = {
  id: "welcome",
  role: "assistant",
  content:
    "Tell me the embodied task you want. I can inspect the mjlab registry, select a G1 environment, prepare an RSL-RL training draft, validate it, and evaluate compatible checkpoints.",
};

const samplePrompts = [
  "Choose the best mjlab task for teaching G1 to climb stairs",
  "Configure a 4,096-world training draft for the selected task",
  "Inspect the reward and curriculum managers for this task",
];

const managerLabels: Record<string, string> = {
  observations: "Observations",
  actions: "Actions",
  rewards: "Rewards",
  terminations: "Terminations",
  events: "Events",
  commands: "Commands",
  curriculum: "Curriculum",
  metrics: "Metrics",
};

const navItems: Array<{ icon: string; label: string; view?: WorkspaceView; assistant?: boolean }> = [
  { icon: "⌁", label: "Overview", view: "environment" },
  { icon: "◇", label: "Environment", view: "environment" },
  { icon: "⌬", label: "Agent", assistant: true },
  { icon: "⌘", label: "Training", view: "training" },
  { icon: "↻", label: "Runs", view: "runs" },
];

async function readJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  const payload = await response.json() as T & { detail?: string };
  if (!response.ok) throw new Error(payload.detail || `Request failed (${response.status})`);
  return payload;
}

function taskPreview(task: MjlabTaskInfo | null): ViewportObject[] {
  if (!task) return [];
  const objects: ViewportObject[] = [
    {
      id: "unitree-g1",
      name: "Unitree G1",
      kind: "robot",
      position: [0, 0, 0],
      yaw_deg: 0,
      dynamic: true,
      details: {
        source: "Google DeepMind MuJoCo Menagerie",
        model: "unitree_g1",
        degrees_of_freedom: 29,
      },
    },
  ];
  const terrain = task.terrain.toLowerCase();
  if (terrain.includes("stairs")) {
    objects.push({
      id: "task-terrain",
      name: task.terrain,
      kind: "stairs",
      position: [1.2, 0, 0],
      yaw_deg: 0,
      color: terrain.includes("realistic") ? "gray" : "blue",
      dynamic: false,
      details: {
        steps: terrain.includes("high") || terrain.includes("steep") ? 8 : 6,
        step_width: 1.45,
        step_height: terrain.includes("steep") ? 0.23 : terrain.includes("high") ? 0.2 : 0.16,
        step_depth: terrain.includes("steep") ? 0.22 : 0.28,
      },
    });
  } else if (terrain.includes("rough")) {
    for (let index = 0; index < 8; index += 1) {
      objects.push({
        id: `rough-patch-${index}`,
        name: `Terrain patch ${index + 1}`,
        kind: "primitive",
        shape: "box",
        position: [0.75 + (index % 4) * 0.55, (Math.floor(index / 4) - 0.5) * 0.72, 0.04 + (index % 3) * 0.035],
        yaw_deg: (index % 2) * 8,
        color: index % 2 ? "gray" : "blue",
        dimensions: [0.48, 0.58, 0.08 + (index % 3) * 0.07],
        dynamic: false,
        details: { source: "terrain generator preview" },
      });
    }
  }
  return objects;
}

function ToolTrace({ events }: { events: ToolEvent[] }) {
  const [expanded, setExpanded] = useState(false);
  if (!events.length) return null;
  const failed = events.some((event) => event.status === "error");
  return (
    <div className="tool-trace">
      <button type="button" onClick={() => setExpanded((value) => !value)} aria-expanded={expanded}>
        <span className={`trace-mark ${failed ? "failed" : ""}`}>⌁</span>
        <span>{events.length} mjlab action{events.length === 1 ? "" : "s"}</span>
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
    return <div className="activity-empty"><span>⌁</span><strong>No activity yet</strong><p>Model and workspace actions will appear here.</p></div>;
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

export default function Home() {
  const [state, setState] = useState<WorkshopState>(emptyState);
  const [tasks, setTasks] = useState<MjlabTaskInfo[]>([]);
  const [view, setView] = useState<WorkspaceView>("environment");
  const [messages, setMessages] = useState<Message[]>([starterMessage]);
  const [manualEvents, setManualEvents] = useState<ToolEvent[]>([]);
  const [assistantTab, setAssistantTab] = useState<"assistant" | "activity">("assistant");
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [operation, setOperation] = useState<string | null>(null);
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [selectedObjectId, setSelectedObjectId] = useState<string | null>(null);
  const [training, setTraining] = useState<TrainingDraft>(initialTraining);
  const [copied, setCopied] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);

  const task = state.workspace.task;
  const previewObjects = useMemo(() => taskPreview(task), [task]);
  const activity = useMemo(
    () => [...manualEvents, ...messages.flatMap((message) => message.tools ?? [])],
    [manualEvents, messages],
  );

  async function refreshState() {
    const nextState = await readJson<WorkshopState>("/api/state");
    setState(nextState);
    setTraining(nextState.workspace.training);
    setApiOnline(true);
    return nextState;
  }

  async function invokeTool<T>(name: string, arguments_: Record<string, unknown> = {}) {
    setOperation(name);
    try {
      const payload = await readJson<ToolResponse<T>>(`/api/tools/${name}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ arguments: arguments_ }),
      });
      setManualEvents((current) => [...current, payload.event]);
      await refreshState();
      return payload.result;
    } finally {
      setOperation(null);
    }
  }

  useEffect(() => {
    let active = true;
    let timer: number | undefined;
    async function boot() {
      try {
        const [taskList, initialState] = await Promise.all([
          readJson<MjlabTaskInfo[]>("/api/mjlab/tasks"),
          readJson<WorkshopState>("/api/state"),
        ]);
        if (!active) return;
        setTasks(taskList);
        let nextState = initialState;
        if (!initialState.workspace.task && taskList.length) {
          const preferred = taskList.find((item) => item.id === "Mjlab-Velocity-Flat-Unitree-G1") ?? taskList[0];
          await readJson<ToolResponse<MjlabTaskInfo>>("/api/tools/select_mjlab_task", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ arguments: { task_id: preferred.id } }),
          });
          nextState = await readJson<WorkshopState>("/api/state");
        }
        if (!active) return;
        setState(nextState);
        setTraining(nextState.workspace.training);
        setApiOnline(true);
        timer = window.setInterval(() => {
          void readJson<WorkshopState>("/api/state")
            .then((value) => { if (active) setState(value); })
            .catch(() => { if (active) setApiOnline(false); });
        }, 2500);
      } catch {
        if (active) setApiOnline(false);
      }
    }
    void boot();
    return () => {
      active = false;
      if (timer !== undefined) window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [messages, busy, assistantTab]);

  async function selectTask(taskId: string) {
    try {
      await invokeTool<MjlabTaskInfo>("select_mjlab_task", { task_id: taskId });
      setSelectedObjectId(null);
      setView("environment");
    } catch (error) {
      setMessages((current) => [...current, {
        id: crypto.randomUUID(),
        role: "assistant",
        content: error instanceof Error ? error.message : "The task could not be selected.",
      }]);
    }
  }

  async function saveTraining(validate: boolean) {
    try {
      await invokeTool<TrainingDraft>("configure_training_draft", {
        num_envs: training.num_envs,
        max_iterations: training.max_iterations,
        learning_rate: training.learning_rate,
        seed: training.seed,
        video: training.video,
        run_name: training.run_name,
      });
      if (validate) await invokeTool<TrainingReadiness>("validate_training_draft");
    } catch (error) {
      setMessages((current) => [...current, {
        id: crypto.randomUUID(),
        role: "assistant",
        content: error instanceof Error ? error.message : "The training draft could not be saved.",
      }]);
      setAssistantTab("assistant");
    }
  }

  async function submit(event?: FormEvent) {
    event?.preventDefault();
    const prompt = input.trim();
    if (!prompt || busy) return;
    setAssistantTab("assistant");
    setMessages((current) => [...current, { id: crypto.randomUUID(), role: "user", content: prompt }]);
    setInput("");
    setBusy(true);
    try {
      const payload = await readJson<ChatResponse>("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: prompt }),
      });
      setMessages((current) => [...current, {
        id: crypto.randomUUID(),
        role: "assistant",
        content: payload.message,
        tools: payload.tools,
      }]);
      if (payload.state) {
        setState(payload.state);
        setTraining(payload.state.workspace.training);
      }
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

  async function copyCommand() {
    const command = state.workspace.readiness?.command;
    if (!command) return;
    await navigator.clipboard.writeText(command);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1600);
  }

  const modelLabel = state.agent_model?.split("/").at(-1) ?? "LLM";
  const statusLabel = apiOnline === false ? "Offline" : apiOnline === null
    ? "Connecting" : state.mjlab_available ? "mjlab ready" : "Demo workspace";
  const selectedTerms = task
    ? Object.values(task.managers).reduce((total, terms) => total + terms.length, 0)
    : 0;

  return (
    <main className="workshop-app">
      <header className="topbar">
        <div className="brand"><Image className="brand-icon" src="/workshop-icon.png" alt="" width={27} height={27} /><strong>Workshop</strong></div>
        <div className="breadcrumb"><span>My Workspace</span><b>/</b><strong>{task?.id ?? "Loading mjlab registry"}</strong><span className="crumb-chevron">⌄</span></div>
        <div className="topbar-actions">
          <span className={`connection-dot ${apiOnline === false ? "offline" : state.mjlab_available ? "" : "warning"}`} />
          <span className="connection-label">{statusLabel}</span>
          <button className="run-button" type="button" disabled={!task || operation !== null} onClick={() => { setView("training"); void saveTraining(true); }}>
            {operation === "validate_training_draft" ? "Validating…" : "Validate setup"}
          </button>
          <button className="settings-button" type="button" title="Workspace settings">⌘</button>
        </div>
      </header>

      <div className="app-grid">
        <nav className="sidebar" aria-label="Workspace navigation">
          <div className="sidebar-top">
            {navItems.map((item) => {
              const active = item.assistant ? false : item.view === view;
              return (
                <button
                  className={active ? "active" : ""}
                  type="button"
                  key={item.label}
                  onClick={() => {
                    if (item.view) setView(item.view);
                    if (item.assistant) setAssistantTab("assistant");
                  }}
                >
                  <span>{item.icon}</span>{item.label}
                </button>
              );
            })}
          </div>
          <div className="sidebar-runtime">
            <span className="runtime-mark">mj</span>
            <div><strong>mjlab</strong><small>{state.backend} · {modelLabel}</small></div>
          </div>
        </nav>

        <section className="scene-workspace mjlab-workspace" aria-label="mjlab workspace">
          <div className="scene-header">
            <div><span className="section-eyebrow">{view === "training" ? "RSL-RL TRAINING" : view === "runs" ? "EVALUATION" : "MJLAB TASK"}</span><h1>{view === "training" ? "Training configuration" : view === "runs" ? "Policy runs" : task?.label ?? "Loading tasks…"}</h1></div>
            <div className="scene-header-meta"><span>{task?.robot ?? "G1"}</span><span>{task?.category ?? "TASK"}</span><span>{state.backend.toUpperCase()}</span></div>
          </div>

          {view === "environment" ? (
            <>
              <div className="task-stage">
                <div className="task-viewport">
                  <SceneViewport
                    objects={previewObjects}
                    playing={state.simulation_status === "running"}
                    simulationTime={state.latest_rollout?.stats.survived_s ?? 0}
                    selectedId={selectedObjectId}
                    onSelect={setSelectedObjectId}
                    modeLabel="Menagerie G1 · mjlab task"
                  />
                  <div className="task-overlay">
                    <span>REGISTERED TASK</span>
                    <strong>{task?.id ?? "No task selected"}</strong>
                    <small>{task ? `${task.experiment_name} · ${task.policy_hz} Hz policy` : "Waiting for mjlab"}</small>
                  </div>
                </div>
                <aside className="manager-panel">
                  <div className="manager-panel-head"><span>MANAGER GRAPH</span><strong>{selectedTerms} terms</strong></div>
                  <div className="manager-list">
                    {Object.entries(managerLabels).map(([key, label]) => {
                      const terms = task?.managers[key] ?? [];
                      return (
                        <article key={key}>
                          <span className={`manager-node ${terms.length ? "active" : ""}`} />
                          <div><strong>{label}</strong><small>{terms.slice(0, 2).join(" · ") || "none"}</small></div>
                          <b>{terms.length}</b>
                        </article>
                      );
                    })}
                  </div>
                </aside>
              </div>

              <div className="scene-dashboard task-dashboard">
                <article><span>Terrain</span><strong>{task?.terrain ?? "—"}</strong><small>registered config</small></article>
                <article><span>Episode</span><strong>{task ? `${task.episode_length_s}s` : "—"}</strong><small>time horizon</small></article>
                <article><span>Policy</span><strong>{task ? `${task.policy_hz} Hz` : "—"}</strong><small>{task?.decimation ?? "—"}× decimation</small></article>
                <article><span>Rewards</span><strong>{task?.managers.rewards?.length ?? 0}</strong><small>weighted terms</small></article>
                <article><span>Curriculum</span><strong>{task?.managers.curriculum?.length ? "Active" : "None"}</strong><small>{task?.managers.curriculum?.[0] ?? "fixed task"}</small></article>
              </div>

              <div className="task-library">
                <div className="task-library-title"><span>REGISTERED G1 TASKS</span><small>{tasks.length} discovered from mjlab</small></div>
                <div className="task-cards">
                  {tasks.map((item) => (
                    <button className={item.id === task?.id ? "selected" : ""} type="button" key={item.id} disabled={operation !== null} onClick={() => void selectTask(item.id)}>
                      <span>{item.category.slice(0, 1)}</span>
                      <div><strong>{item.terrain}</strong><small>{item.category} · {item.managers.rewards?.length ?? 0} rewards</small></div>
                    </button>
                  ))}
                </div>
              </div>
            </>
          ) : null}

          {view === "training" ? (
            <div className="training-view">
              <div className="training-intro">
                <span className="section-eyebrow">SELECTED FOUNDATION</span>
                <h2>{task?.label ?? "Select a task first"}</h2>
                <p>Configure an in-memory RSL-RL draft against the real mjlab task schema. Validation produces a reproducible launch command; Workshop does not start GPU training yet.</p>
              </div>
              <div className="training-layout">
                <form className="training-form" onSubmit={(event) => { event.preventDefault(); void saveTraining(false); }}>
                  <label><span>Parallel worlds</span><input type="number" min="1" max="16384" value={training.num_envs} onChange={(event) => setTraining((current) => ({ ...current, num_envs: Number(event.target.value), status: "draft" }))} /></label>
                  <label><span>Iterations</span><input type="number" min="1" max="1000000" value={training.max_iterations} onChange={(event) => setTraining((current) => ({ ...current, max_iterations: Number(event.target.value), status: "draft" }))} /></label>
                  <label><span>Learning rate</span><input type="number" min="0.000001" max="1" step="0.0001" value={training.learning_rate} onChange={(event) => setTraining((current) => ({ ...current, learning_rate: Number(event.target.value), status: "draft" }))} /></label>
                  <label><span>Seed</span><input type="number" min="0" value={training.seed} onChange={(event) => setTraining((current) => ({ ...current, seed: Number(event.target.value), status: "draft" }))} /></label>
                  <label className="wide"><span>Run name</span><input type="text" maxLength={64} value={training.run_name} onChange={(event) => setTraining((current) => ({ ...current, run_name: event.target.value, status: "draft" }))} /></label>
                  <label className="video-toggle"><input type="checkbox" checked={training.video} onChange={(event) => setTraining((current) => ({ ...current, video: event.target.checked, status: "draft" }))} /><span>Record training video</span></label>
                  <div className="training-actions">
                    <button type="submit" disabled={!task || operation !== null}>Save draft</button>
                    <button className="primary" type="button" disabled={!task || operation !== null} onClick={() => void saveTraining(true)}>Validate setup</button>
                  </div>
                </form>

                <aside className={`readiness-card ${state.workspace.readiness?.ready ? "ready" : ""}`}>
                  <div className="readiness-head"><span>{state.workspace.readiness ? (state.workspace.readiness.ready ? "READY" : "REVIEW") : "DRAFT"}</span><strong>{state.workspace.readiness ? "Launch plan" : "Not validated"}</strong></div>
                  {state.workspace.readiness ? (
                    <>
                      <div className="readiness-checks">{state.workspace.readiness.checks.map((check) => <p key={check}><i>✓</i>{check}</p>)}</div>
                      {state.workspace.readiness.warnings.map((warning) => <p className="readiness-warning" key={warning}>△ {warning}</p>)}
                      <div className="command-block"><code>{state.workspace.readiness.command}</code><button type="button" onClick={() => void copyCommand()}>{copied ? "Copied" : "Copy"}</button></div>
                    </>
                  ) : <p className="readiness-empty">Save and validate the draft to generate an exact mjlab command.</p>}
                </aside>
              </div>
              <div className="training-pipeline">
                <article><span>01</span><strong>Task registry</strong><small>{task?.id ?? "Select task"}</small></article>
                <i>→</i>
                <article><span>02</span><strong>GPU worlds</strong><small>{training.num_envs.toLocaleString()} parallel envs</small></article>
                <i>→</i>
                <article><span>03</span><strong>RSL-RL · PPO</strong><small>{training.max_iterations.toLocaleString()} iterations</small></article>
                <i>→</i>
                <article><span>04</span><strong>Checkpoints</strong><small>every {task?.save_interval ?? "—"} iterations</small></article>
              </div>
            </div>
          ) : null}

          {view === "runs" ? (
            <div className="runs-view">
              <div className="runs-hero"><span className="section-eyebrow">LATEST EVIDENCE</span><h2>{state.latest_rollout ? state.latest_rollout.environment_id : "No policy rollout yet"}</h2><p>{state.latest_rollout ? `Checkpoint ${state.latest_rollout.checkpoint_name}` : "Ask the agent to evaluate a compatible checkpoint on the selected mjlab task."}</p></div>
              {state.latest_rollout ? (
                <div className="run-metrics">
                  <article><span>Mean reward</span><strong>{state.latest_rollout.stats.mean_reward.toFixed(2)}</strong></article>
                  <article><span>Falls</span><strong>{state.latest_rollout.stats.falls}</strong></article>
                  <article><span>Tracking error</span><strong>{state.latest_rollout.stats.velocity_tracking_error_mps.toFixed(3)} m/s</strong></article>
                  <article><span>Survived</span><strong>{state.latest_rollout.stats.survived_s.toFixed(1)} s</strong></article>
                </div>
              ) : <div className="empty-run"><span>↻</span><strong>Evaluation history is empty</strong><p>Runs remain bounded, checkpoint-compatible, and evidence-backed.</p></div>}
            </div>
          ) : null}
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
                  <div className="message-content"><div className="message-meta"><strong>Workshop</strong><span>planning mjlab actions</span></div><div className="thinking"><i /><i /><i /></div></div>
                </article>
              ) : null}
              <div ref={endRef} />
            </div>
          ) : <ActivityPanel events={activity} />}

          <div className="assistant-composer-wrap">
            {messages.length === 1 ? <div className="prompt-chips">{samplePrompts.map((prompt) => <button key={prompt} type="button" onClick={() => { setInput(prompt); setAssistantTab("assistant"); }}>{prompt}</button>)}</div> : null}
            {apiOnline === true && !state.agent_configured ? <div className="config-warning">Configure an LLM provider and restart Workshop.</div> : null}
            <form className="assistant-composer" onSubmit={submit}>
              <textarea aria-label="Message Workshop" placeholder="Describe an mjlab task or training goal…" value={input} rows={2} onChange={(event) => setInput(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void submit(); } }} />
              <button type="submit" disabled={!input.trim() || busy || !state.agent_configured} aria-label="Send message">↗</button>
            </form>
            <p>LLM-directed · registered mjlab tools · training fenced</p>
          </div>
        </aside>
      </div>
    </main>
  );
}
