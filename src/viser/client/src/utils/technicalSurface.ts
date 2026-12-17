import React from "react";
import { ViewerContext } from "../ViewerContext";

/** Color the technical render draws every mesh surface in, unlit, or null
 * when the meshes keep their own material (see
 * `configure_technical_render(surface_color=...)`). */
export function useTechnicalSurfaceColor(): [number, number, number] | null {
  const viewer = React.useContext(ViewerContext)!;
  return viewer.useEnvironment((state) => state.technicalRender.surface_color);
}
