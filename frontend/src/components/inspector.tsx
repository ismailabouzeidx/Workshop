import { Box, ChevronDown, Settings2 } from "lucide-react";
import type { Entity, Vector3 } from "../simulation/types";
import { ShapeIcon } from "./shape-icon";

function VectorFields({
  label,
  values,
  unit,
}: {
  label: string;
  values: Vector3;
  unit: string;
}) {
  return (
    <div className="vector-field">
      <div className="field-label">
        {label}
        <span>{unit}</span>
      </div>
      <div className="vector-values">
        {values.map((value, index) => (
          <div key={index}>
            <span className={`axis-${index}`}>{["X", "Y", "Z"][index]}</span>
            <code>{value.toFixed(3)}</code>
          </div>
        ))}
      </div>
    </div>
  );
}

export function Inspector({ entity }: { entity?: Entity }) {
  if (!entity)
    return (
      <div className="inspector-empty">
        <Box size={25} />
        <p>Select an object to inspect it.</p>
      </div>
    );
  return (
    <>
      <div className="entity-heading">
        <div className="entity-icon" style={{ color: entity.color }}>
          <ShapeIcon shape={entity.shape} size={23} />
        </div>
        <div>
          <h2>{entity.name}</h2>
          <span>{entity.mass ? "Dynamic body" : "Static body"}</span>
        </div>
        <span className="entity-color" style={{ background: entity.color }} />
      </div>
      <section className="inspector-section">
        <h3>
          <ChevronDown size={13} />
          Transform<span className="read-only">LIVE</span>
        </h3>
        <VectorFields label="Position" values={entity.position} unit="m" />
        <div className="field-label quaternion-label">
          Orientation<span>w · x · y · z</span>
        </div>
        <div className="quaternion-values">
          {entity.quaternion.map((value, i) => (
            <code key={i}>{value.toFixed(2)}</code>
          ))}
        </div>
        <p className="field-note">World coordinates · Z up</p>
      </section>
      <section className="inspector-section">
        <h3>
          <ChevronDown size={13} />
          {entity.mass ? "Rigid body" : "Geometry"}
        </h3>
        <dl className="properties">
          <div>
            <dt>Shape</dt>
            <dd className="capitalize">{entity.shape}</dd>
          </div>
          <div>
            <dt>Motion</dt>
            <dd>{entity.mass ? "Dynamic" : "Static"}</dd>
          </div>
          {entity.mass > 0 && (
            <div>
              <dt>Mass</dt>
              <dd>
                {entity.mass.toFixed(2)} <span>kg</span>
              </dd>
            </div>
          )}
          <div>
            <dt>Collision</dt>
            <dd>
              <span className="property-dot" />
              Enabled
            </dd>
          </div>
        </dl>
        {entity.shape === "box" && (
          <VectorFields label="Dimensions" values={entity.size} unit="m" />
        )}
        {entity.shape === "sphere" && (
          <dl className="properties">
            <div>
              <dt>Radius</dt>
              <dd>
                {entity.size[0].toFixed(2)} <span>m</span>
              </dd>
            </div>
          </dl>
        )}
        {entity.mass > 0 && (
          <VectorFields
            label="Linear velocity"
            values={entity.velocity}
            unit="m/s"
          />
        )}
      </section>
      <section className="inspector-section world-settings">
        <h3>
          <Settings2 size={13} />
          World
        </h3>
        <dl className="properties">
          <div>
            <dt>Gravity</dt>
            <dd>
              −9.81 <span>m/s²</span>
            </dd>
          </div>
          <div>
            <dt>Ground friction</dt>
            <dd>0.8</dd>
          </div>
          <div>
            <dt>Physics</dt>
            <dd>
              mjlab <span>/ MuJoCo Warp</span>
            </dd>
          </div>
        </dl>
      </section>
    </>
  );
}
