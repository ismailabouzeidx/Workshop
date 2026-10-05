// Wire coordinates: meters, Z-up, and quaternions in (w, x, y, z) order.
export type Vector3 = [number, number, number];
export type Entity = {
  id: string;
  name: string;
  shape: "box" | "sphere" | "plane";
  size: Vector3;
  position: Vector3;
  quaternion: [number, number, number, number];
  velocity: Vector3;
  color: string;
  mass: number;
};

export type Snapshot = {
  revision: number;
  status: "paused" | "initializing" | "running" | "error";
  time: number;
  steps: number;
  timestep: number;
  backend: string;
  device: string;
  error: string | null;
  entities: Entity[];
};

export type Command = "play" | "pause" | "reset" | "step";
export type Connection = "connecting" | "online" | "offline";
export type LogEntry = {
  id: number;
  time: string;
  message: string;
  error?: boolean;
};
