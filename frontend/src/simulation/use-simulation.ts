import { useCallback, useEffect, useRef, useState } from "react";
import type { Command, Connection, LogEntry, Snapshot } from "./types";

export function useSimulation() {
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [connection, setConnection] = useState<Connection>("connecting");
  const [busy, setBusy] = useState<Command | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const commandPending = useRef(false);
  const lastError = useRef<string | null>(null);

  const log = useCallback((message: string, error = false) => {
    setLogs((entries) => [
      ...entries.slice(-39),
      {
        id: Date.now() + Math.random(),
        time: new Date().toLocaleTimeString([], { hour12: false }),
        message,
        error,
      },
    ]);
  }, []);

  const recordError = useCallback(
    (message: string) => {
      if (lastError.current !== message) log(message, true);
      lastError.current = message;
    },
    [log],
  );

  const acceptSnapshot = useCallback((next: Snapshot) => {
    setSnapshot((current) =>
      !current || next.revision >= current.revision ? next : current,
    );
  }, []);

  useEffect(() => {
    let active = true;
    let socket: WebSocket;
    let timer: ReturnType<typeof setTimeout>;
    let attempts = 0;
    let firstFrame = true;

    function connect() {
      const protocol = location.protocol === "https:" ? "wss:" : "ws:";
      socket = new WebSocket(
        `${protocol}//${location.host}/api/simulation/stream`,
      );
      socket.onopen = () => {
        if (!active) return;
        attempts = 0;
        firstFrame = true;
        setConnection("online");
        log("Connected to the simulation service.");
      };
      socket.onmessage = (event) => {
        if (!active) return;
        const message = JSON.parse(event.data);
        if (message.type !== "heartbeat") {
          // A restarted server begins at revision zero; its first frame replaces stale state.
          if (firstFrame) setSnapshot(message as Snapshot);
          else acceptSnapshot(message as Snapshot);
          firstFrame = false;
          if (message.error) recordError(message.error);
        }
      };
      socket.onerror = () => socket.close();
      socket.onclose = () => {
        if (!active) return;
        setConnection("offline");
        log("Connection lost. Reconnecting…", true);
        timer = setTimeout(connect, Math.min(1000 * 2 ** attempts++, 10000));
      };
    }

    connect();
    return () => {
      active = false;
      clearTimeout(timer);
      socket.close();
    };
  }, [acceptSnapshot, log, recordError]);

  const command = useCallback(
    async (action: Command) => {
      if (commandPending.current || connection !== "online") return false;
      commandPending.current = true;
      setBusy(action);
      setError(null);
      lastError.current = null;
      try {
        const response = await fetch("/api/simulation/control", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ command: action }),
        });
        if (
          !response.headers.get("content-type")?.includes("application/json")
        ) {
          throw new Error(
            "The simulation service is unavailable. Check the server and retry.",
          );
        }
        const payload = await response.json();
        if (!response.ok)
          throw new Error(payload.detail ?? "Simulation command failed.");
        acceptSnapshot(payload as Snapshot);
        log(
          {
            play: "Simulation running.",
            pause: "Simulation paused.",
            step: "Advanced one physics step.",
            reset: "Scene reset to its initial state.",
          }[action],
        );
        return true;
      } catch (error) {
        const message =
          error instanceof Error ? error.message : "Simulation command failed.";
        setError(message);
        recordError(message);
        return false;
      } finally {
        commandPending.current = false;
        setBusy(null);
      }
    },
    [acceptSnapshot, connection, log, recordError],
  );

  return {
    snapshot,
    connection,
    busy,
    error: error ?? snapshot?.error,
    command,
    logs,
  };
}
