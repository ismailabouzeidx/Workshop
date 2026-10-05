import { Canvas, type ThreeEvent, useThree } from "@react-three/fiber";
import {
  Edges,
  GizmoHelper,
  GizmoViewport,
  OrbitControls,
} from "@react-three/drei";
import { useEffect, useRef, useState } from "react";
import { Focus, Grid2X2, RotateCcw } from "lucide-react";
import type { OrbitControls as Controls } from "three-stdlib";
import type { Entity } from "../simulation/types";

type Props = {
  entities: Entity[];
  selectedId: string | null;
  onSelect: (id: string | null) => void;
};

function Camera({
  request,
}: {
  request: { nonce: number; position?: Entity["position"] };
}) {
  const ref = useRef<Controls>(null);
  const { camera } = useThree();
  useEffect(() => {
    const target = request.position
      ? [request.position[0], request.position[2], -request.position[1]]
      : [0, 0.9, 0];
    camera.position.set(target[0] + 5.4, target[1] + 3.5, target[2] + 6.4);
    ref.current?.target.set(target[0], target[1], target[2]);
    ref.current?.update();
  }, [camera, request]);
  return (
    <OrbitControls
      ref={ref}
      makeDefault
      enableDamping
      minDistance={1}
      maxDistance={40}
    />
  );
}

function SceneEntity({
  entity,
  selected,
  onSelect,
}: {
  entity: Entity;
  selected: boolean;
  onSelect: (id: string) => void;
}) {
  const [w, x, y, z] = entity.quaternion;
  function select(event: ThreeEvent<MouseEvent>) {
    event.stopPropagation();
    onSelect(entity.id);
  }
  return (
    <mesh
      position={entity.position}
      quaternion={[x, y, z, w]}
      castShadow={entity.mass > 0}
      receiveShadow
      onClick={select}
    >
      {entity.shape === "box" && <boxGeometry args={entity.size} />}
      {entity.shape === "sphere" && (
        <sphereGeometry args={[entity.size[0], 40, 24]} />
      )}
      {entity.shape === "plane" && (
        <planeGeometry args={[entity.size[0], entity.size[1]]} />
      )}
      <meshStandardMaterial
        color={entity.color}
        roughness={entity.mass ? 0.32 : 0.95}
        metalness={entity.mass ? 0.15 : 0}
        emissive={selected && entity.mass ? "#6471c5" : "#000000"}
        emissiveIntensity={0.18}
      />
      {selected && entity.shape === "box" && <Edges color="#d6ddff" />}
    </mesh>
  );
}

export function SceneViewport({ entities, selectedId, onSelect }: Props) {
  const [grid, setGrid] = useState(true);
  const [cameraRequest, setCameraRequest] = useState<{
    nonce: number;
    position?: Entity["position"];
  }>({ nonce: 0 });
  const selected = entities.find((entity) => entity.id === selectedId);

  return (
    <div className="scene-viewport">
      <Canvas
        shadows="percentage"
        dpr={[1, 1.75]}
        camera={{ position: [5.4, 4.4, 6.4], fov: 42 }}
        onPointerMissed={() => onSelect(null)}
        gl={{ antialias: true }}
      >
        <color attach="background" args={["#191d23"]} />
        <fog attach="fog" args={["#191d23", 16, 36]} />
        <ambientLight intensity={0.7} />
        <hemisphereLight args={["#e7edff", "#30333b", 1.8]} />
        <directionalLight
          position={[3, 8, 5]}
          intensity={3}
          castShadow
          shadow-mapSize={[2048, 2048]}
          shadow-camera-left={-8}
          shadow-camera-right={8}
          shadow-camera-top={8}
          shadow-camera-bottom={-8}
          shadow-bias={-0.0005}
        />
        <group rotation={[-Math.PI / 2, 0, 0]}>
          {entities.map((entity) => (
            <SceneEntity
              key={entity.id}
              entity={entity}
              selected={entity.id === selectedId}
              onSelect={onSelect}
            />
          ))}
        </group>
        {grid && (
          <gridHelper
            args={[40, 40, "#4c5361", "#2b313b"]}
            position={[0, 0.002, 0]}
          />
        )}
        <Camera request={cameraRequest} />
        <GizmoHelper alignment="bottom-right" margin={[56, 55]}>
          <GizmoViewport
            axisColors={["#d58989", "#8aa8e8", "#85b49a"]}
            labels={["X", "Z", "−Y"]}
            labelColor="#fff"
          />
        </GizmoHelper>
      </Canvas>
      <div className="viewport-tools" aria-label="Viewport controls">
        <button
          title="Toggle grid"
          aria-label="Toggle grid"
          aria-pressed={grid}
          onClick={() => setGrid(!grid)}
        >
          <Grid2X2 size={16} />
        </button>
        <button
          title="Focus selection"
          aria-label="Focus selection"
          disabled={!selected}
          onClick={() =>
            setCameraRequest((current) => ({
              nonce: current.nonce + 1,
              position: selected?.position,
            }))
          }
        >
          <Focus size={16} />
        </button>
        <span />
        <button
          title="Reset camera"
          aria-label="Reset camera"
          onClick={() =>
            setCameraRequest((current) => ({ nonce: current.nonce + 1 }))
          }
        >
          <RotateCcw size={15} />
        </button>
      </div>
      <div className="perspective-label">
        Perspective <span>·</span> Lit
      </div>
      <div className="navigation-hint">
        Drag to orbit <span>·</span> Right drag to pan <span>·</span> Scroll to
        zoom
      </div>
    </div>
  );
}
