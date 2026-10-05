import { Box, ChevronDown, Layers } from "lucide-react";
import type { Entity } from "../simulation/types";
import { ShapeIcon } from "./shape-icon";

type Props = {
  entities: Entity[];
  selectedId: string | null;
  onSelect: (id: string) => void;
};

export function SceneHierarchy({ entities, selectedId, onSelect }: Props) {
  return (
    <aside className="scene-panel" aria-label="Scene hierarchy">
      <div className="panel-title">
        <span>Hierarchy</span>
        <span className="subtle-count">{entities.length}</span>
      </div>
      <div className="scene-root">
        <ChevronDown size={13} />
        <Layers size={14} />
        Untitled scene
      </div>
      <div className="scene-tree">
        {entities.map((entity) => (
          <button
            key={entity.id}
            className={selectedId === entity.id ? "selected" : ""}
            onClick={() => onSelect(entity.id)}
            aria-pressed={selectedId === entity.id}
          >
            <span className="tree-indent" />
            <span style={{ color: entity.mass ? entity.color : undefined }}>
              <ShapeIcon shape={entity.shape} />
            </span>
            <span>{entity.name}</span>
            {entity.mass > 0 && <i className="dynamic-dot" />}
          </button>
        ))}
      </div>
      <div className="scene-panel-bottom">
        <div className="scene-info">
          <span className="mini-eyebrow">CURRENT SCENE</span>
          <strong>A place to begin.</strong>
          <p>Two bodies, a ground plane, and real physics.</p>
        </div>
        <div className="next-milestone">
          <Box size={16} />
          <div>
            <span>Up next</span>
            <strong>Robots & spawning</strong>
            <p>Google DeepMind Menagerie</p>
          </div>
        </div>
      </div>
    </aside>
  );
}
