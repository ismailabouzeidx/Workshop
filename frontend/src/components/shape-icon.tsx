import { Box, Circle, Grid2X2 } from "lucide-react";
import type { Entity } from "../simulation/types";

export function ShapeIcon({
  shape,
  size = 15,
}: {
  shape: Entity["shape"];
  size?: number;
}) {
  const Icon = shape === "box" ? Box : shape === "sphere" ? Circle : Grid2X2;
  return <Icon size={size} strokeWidth={1.5} />;
}
