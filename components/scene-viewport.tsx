"use client";

/* eslint-disable react/no-unknown-property -- React Three Fiber uses JSX properties from Three.js. */

import { Canvas, ThreeEvent, useThree } from "@react-three/fiber";
import {
  ContactShadows,
  Edges,
  GizmoHelper,
  GizmoViewport,
  Html,
  OrbitControls,
  useGLTF,
} from "@react-three/drei";
import { Suspense, useEffect, useMemo, useRef, useState } from "react";
import type { Mesh } from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";

const UNITREE_G1_MODEL = "/models/unitree-g1/unitree-g1.glb";

export type ViewportObject = {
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

type CameraCommand = {
  name: "perspective" | "top" | "front" | "right" | "focus";
  nonce: number;
};

type SceneViewportProps = {
  objects: ViewportObject[];
  playing: boolean;
  simulationTime: number;
  selectedId: string | null;
  onSelect: (objectId: string | null) => void;
  modeLabel?: string;
};

const palette: Record<string, string> = {
  red: "#e34d3f",
  orange: "#f08b32",
  yellow: "#e8bc43",
  green: "#49a970",
  blue: "#4d82e6",
  purple: "#9a6bd1",
  white: "#e8edf1",
  gray: "#77828b",
  black: "#20262b",
};

function worldPosition(position: number[]): [number, number, number] {
  return [position[0] ?? 0, position[2] ?? 0, -(position[1] ?? 0)];
}

function CameraRig({ command, focus }: { command: CameraCommand; focus: [number, number, number] }) {
  const controls = useRef<OrbitControlsImpl>(null);
  const { camera } = useThree();

  useEffect(() => {
    const target = command.name === "focus" ? focus : ([0, 0.65, 0] as const);
    const positions: Record<Exclude<CameraCommand["name"], "focus">, [number, number, number]> = {
      perspective: [4.6, 3.2, 5.2],
      top: [0.001, 8, 0.001],
      front: [5.8, 1.6, 0],
      right: [0, 1.6, 5.8],
    };
    const position = command.name === "focus"
      ? ([target[0] + 2.6, target[1] + 1.8, target[2] + 2.8] as const)
      : positions[command.name];
    camera.position.set(...position);
    camera.up.set(0, 1, 0);
    camera.lookAt(...target);
    controls.current?.target.set(...target);
    controls.current?.update();
  }, [camera, command, focus]);

  return (
    <OrbitControls
      ref={controls}
      makeDefault
      enableDamping
      dampingFactor={0.08}
      minDistance={0.7}
      maxDistance={35}
      maxPolarAngle={Math.PI / 2 - 0.015}
    />
  );
}

function SelectionLabel({
  name,
  kind,
  position = [0, 0.32, 0],
}: {
  name: string;
  kind: string;
  position?: [number, number, number];
}) {
  return (
    <Html position={position} center distanceFactor={7} style={{ pointerEvents: "none" }}>
      <div className="viewport-label"><strong>{name}</strong><span>{kind}</span></div>
    </Html>
  );
}

function PrimitiveObject({ object, selected, onSelect }: {
  object: ViewportObject;
  selected: boolean;
  onSelect: (event: ThreeEvent<MouseEvent>) => void;
}) {
  const [sizeX = 0.4, sizeY = 0.4, sizeZ = 0.4] = object.dimensions ?? [];
  const color = palette[object.color ?? "gray"] ?? palette.gray;
  const shape = object.shape ?? "box";

  return (
    <group
      name={object.id}
      position={worldPosition(object.position)}
      rotation={[0, -object.yaw_deg * Math.PI / 180, 0]}
      onClick={onSelect}
    >
      <mesh castShadow receiveShadow>
        {shape === "sphere" ? <sphereGeometry args={[sizeX / 2, 32, 18]} /> : null}
        {shape === "cylinder" ? <cylinderGeometry args={[sizeX / 2, sizeX / 2, sizeZ, 32]} /> : null}
        {shape === "capsule" ? <capsuleGeometry args={[sizeX / 2, Math.max(0.01, sizeZ - sizeX), 8, 16]} /> : null}
        {shape === "cube" || shape === "box" ? <boxGeometry args={[sizeX, sizeZ, sizeY]} /> : null}
        <meshStandardMaterial color={color} roughness={0.5} metalness={0.05} emissive={selected ? "#5b6cff" : "#000000"} emissiveIntensity={selected ? 0.26 : 0} />
        {selected ? <Edges color="#8994ff" lineWidth={2} /> : null}
      </mesh>
      {selected ? <SelectionLabel name={object.name} kind={shape} /> : null}
    </group>
  );
}

function G1Robot({ object, selected, onSelect }: {
  object: ViewportObject;
  selected: boolean;
  onSelect: (event: ThreeEvent<MouseEvent>) => void;
}) {
  const { scene } = useGLTF(UNITREE_G1_MODEL);
  const model = useMemo(() => scene.clone(true), [scene]);

  useEffect(() => {
    model.traverse((node) => {
      const mesh = node as Mesh;
      if (!mesh.isMesh) return;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
    });
  }, [model]);

  return (
    <group
      name={object.id}
      position={worldPosition(object.position)}
      rotation={[0, -object.yaw_deg * Math.PI / 180, 0]}
      onClick={onSelect}
    >
      <primitive object={model} />
      {selected ? (
        <mesh position={[0.15, 0.66, 0]}>
          <boxGeometry args={[0.55, 1.36, 0.48]} />
          <meshBasicMaterial transparent opacity={0} depthWrite={false} />
          <Edges color="#8994ff" lineWidth={1.5} />
        </mesh>
      ) : null}
      {selected ? (
        <SelectionLabel
          name={object.name}
          kind="Menagerie · 29 DoF"
          position={[0.15, 1.47, 0]}
        />
      ) : null}
    </group>
  );
}

function G1Loading({ object }: { object: ViewportObject }) {
  return (
    <group position={worldPosition(object.position)}>
      <Html position={[0, 0.72, 0]} center style={{ pointerEvents: "none" }}>
        <div className="viewport-model-loading">
          <span />
          Loading Menagerie G1
        </div>
      </Html>
    </group>
  );
}

function StairsObject({ object, selected, onSelect }: {
  object: ViewportObject;
  selected: boolean;
  onSelect: (event: ThreeEvent<MouseEvent>) => void;
}) {
  const steps = Number(object.details.steps ?? 5);
  const width = Number(object.details.step_width ?? 1);
  const height = Number(object.details.step_height ?? 0.16);
  const depth = Number(object.details.step_depth ?? 0.28);
  const color = palette[object.color ?? "gray"] ?? palette.gray;
  return (
    <group
      name={object.id}
      position={worldPosition(object.position)}
      rotation={[0, -object.yaw_deg * Math.PI / 180, 0]}
      onClick={onSelect}
    >
      {Array.from({ length: steps }, (_, index) => {
        const totalHeight = height * (index + 1);
        return (
          <mesh key={index} position={[depth * (index + 0.5), totalHeight / 2, 0]} castShadow receiveShadow>
            <boxGeometry args={[depth, totalHeight, width]} />
            <meshStandardMaterial color={color} roughness={0.75} emissive={selected ? "#5b6cff" : "#000000"} emissiveIntensity={selected ? 0.18 : 0} />
            {selected ? <Edges color="#8994ff" lineWidth={1.5} /> : null}
          </mesh>
        );
      })}
      {selected ? <SelectionLabel name={object.name} kind={`${steps} steps`} /> : null}
    </group>
  );
}

function SceneObjectMesh({ object, selected, onSelect }: {
  object: ViewportObject;
  selected: boolean;
  onSelect: (objectId: string) => void;
}) {
  const select = (event: ThreeEvent<MouseEvent>) => {
    event.stopPropagation();
    onSelect(object.id);
  };
  if (object.kind === "robot") {
    return (
      <Suspense fallback={<G1Loading object={object} />}>
        <G1Robot object={object} selected={selected} onSelect={select} />
      </Suspense>
    );
  }
  if (object.kind === "stairs") return <StairsObject object={object} selected={selected} onSelect={select} />;
  return <PrimitiveObject object={object} selected={selected} onSelect={select} />;
}

export function SceneViewport({
  objects,
  playing,
  simulationTime,
  selectedId,
  onSelect,
  modeLabel = "Browser viewport",
}: SceneViewportProps) {
  const [cameraCommand, setCameraCommand] = useState<CameraCommand>({ name: "perspective", nonce: 0 });
  const selected = objects.find((object) => object.id === selectedId) ?? null;
  const focus = useMemo(() => worldPosition(selected?.position ?? [0, 0, 0.6]), [selected?.position]);
  const commandCamera = (name: CameraCommand["name"]) => {
    setCameraCommand((current) => ({ name, nonce: current.nonce + 1 }));
  };

  return (
    <div className="webgl-viewport">
      <Canvas
        shadows="basic"
        dpr={[1, 1.75]}
        camera={{ position: [4.6, 3.2, 5.2], fov: 44, near: 0.03, far: 160 }}
        onPointerMissed={() => onSelect(null)}
        gl={{ antialias: true, alpha: false }}
      >
        <color attach="background" args={["#111518"]} />
        <fog attach="fog" args={["#111518", 14, 42]} />
        <ambientLight intensity={1.3} />
        <hemisphereLight args={["#dbe8ff", "#29312e", 1.6]} />
        <directionalLight position={[5, 8, 4]} intensity={2.4} castShadow shadow-mapSize={[2048, 2048]} />
        <gridHelper args={[80, 80, "#465059", "#252c31"]} position={[0, 0.001, 0]} />
        <mesh rotation={[-Math.PI / 2, 0, 0]} receiveShadow onClick={() => onSelect(null)}>
          <planeGeometry args={[80, 80]} />
          <shadowMaterial color="#020405" transparent opacity={0.34} />
        </mesh>
        {objects.map((object) => (
          <SceneObjectMesh key={object.id} object={object} selected={object.id === selectedId} onSelect={onSelect} />
        ))}
        <ContactShadows position={[0, 0.012, 0]} opacity={0.32} scale={24} blur={2.6} far={10} />
        <CameraRig command={cameraCommand} focus={focus} />
        <GizmoHelper alignment="bottom-right" margin={[72, 58]}>
          <GizmoViewport axisColors={["#e5635c", "#61b77a", "#5d8ee6"]} labelColor="#eef3f7" />
        </GizmoHelper>
      </Canvas>

      <div className="viewport-toolbar" aria-label="Viewport camera controls">
        <button type="button" onClick={() => commandCamera("perspective")} title="Perspective view">Persp</button>
        <button type="button" onClick={() => commandCamera("top")} title="Top view">Top</button>
        <button type="button" onClick={() => commandCamera("front")} title="Front view">Front</button>
        <button type="button" onClick={() => commandCamera("right")} title="Right view">Right</button>
        <span />
        <button type="button" disabled={!selected} onClick={() => commandCamera("focus")} title="Focus selection">Focus</button>
      </div>

      <div className="viewport-badge viewport-badge-left">
        <span className={`viewport-live-dot ${playing ? "playing" : ""}`} />
        {modeLabel}
      </div>
      <div className="viewport-badge viewport-badge-right">t {simulationTime.toFixed(3)} s</div>
      {!objects.length ? (
        <div className="viewport-empty">
          <span className="viewport-empty-mark">+</span>
          <strong>Empty world</strong>
          <p>Select an mjlab task to load its robot and terrain.</p>
        </div>
      ) : null}
      <div className="viewport-hint">LMB orbit · RMB pan · wheel zoom</div>
    </div>
  );
}

useGLTF.preload(UNITREE_G1_MODEL);
