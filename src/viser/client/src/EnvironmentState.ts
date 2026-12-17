import React from "react";
import { createStore } from "./store";
import {
  EnvironmentMapMessage,
  FogMessage,
  TechnicalRenderMessage,
} from "./WebsocketMessages";

export type EnvironmentState = {
  technicalRender: TechnicalRenderMessage;
  enableDefaultLights: boolean;
  enableDefaultLightsShadows: boolean;
  environmentMap: EnvironmentMapMessage;
  fog: FogMessage;
};

/** The server-un-configured defaults. Exported so playback can restore them
 * on loop/scrub -- env map / fog / lights are set imperatively and, unlike
 * scene nodes, have no per-frame reset otherwise. */
export function defaultEnvironmentState(): EnvironmentState {
  return {
    enableDefaultLights: true,
    enableDefaultLightsShadows: true,
    environmentMap: {
      type: "EnvironmentMapMessage",
      hdri: "city",
      background: false,
      background_blurriness: 0,
      background_intensity: 1.0,
      background_wxyz: [1, 0, 0, 0],
      environment_intensity: 1.0,
      environment_wxyz: [1, 0, 0, 0],
    },
    fog: {
      type: "FogMessage",
      near: 10.0,
      far: 50.0,
      color: [255, 255, 255],
      enabled: false,
    },
    technicalRender: {
      type: "TechnicalRenderMessage",
      edges: false,
      silhouettes: false,
      edge_color: [0, 0, 0],
      edge_width: 1.5,
      crease_angle: Math.PI / 6,
      surface_color: null,
      ground_shadow: false,
      ground_shadow_opacity: 0.25,
      ambient_occlusion: false,
      ao_radius: 0.25,
      ao_intensity: 1.0,
    },
  };
}

/** Declare an environment state, and return a hook for accessing it. Note that we put
effort into avoiding a global state! */
export function useEnvironmentState() {
  return React.useState(() => createStore(defaultEnvironmentState()))[0];
}
