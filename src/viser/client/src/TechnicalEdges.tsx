import React from "react";
import * as THREE from "three";
import { ViewerContext } from "./ViewerContext";
import {
  TECHNICAL_EDGES,
  buildTechnicalEdgeGeometry,
} from "./utils/technicalEdges";

/**
 * Screen-space wide lines, one instanced quad per edge.
 *
 * Edges with two face normals are only drawn on the silhouette (one face
 * towards the camera, the other away); edges with zero normals always. The
 * lines are pulled slightly towards the camera so the surface they lie on
 * does not hide them.
 */
function createEdgeMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      diffuse: { value: new THREE.Color(0, 0, 0) },
      linewidth: { value: 1.5 },
      resolution: { value: new THREE.Vector2(1, 1) },
    },
    side: THREE.DoubleSide,
    toneMapped: false,
    vertexShader: /* glsl */ `
      uniform float linewidth;
      uniform vec2 resolution;
      attribute vec3 instanceStart;
      attribute vec3 instanceEnd;
      attribute vec3 normalA;
      attribute vec3 normalB;

      // Fraction of the distance to the camera the lines are pulled forward.
      const float DEPTH_BIAS = 5e-4;
      const vec4 CULLED = vec4(2.0, 2.0, 2.0, 1.0);

      void main() {
        vec4 start = modelViewMatrix * vec4(instanceStart, 1.0);
        vec4 end = modelViewMatrix * vec4(instanceEnd, 1.0);
        bool perspective = projectionMatrix[2][3] == -1.0;

        // Silhouette test.
        if (dot(normalA, normalA) > 0.25) {
          vec3 toEye = perspective
            ? -0.5 * (start.xyz + end.xyz)
            : vec3(0.0, 0.0, 1.0);
          float facingA = dot(normalMatrix * normalA, toEye);
          float facingB = dot(normalMatrix * normalB, toEye);
          if (facingA * facingB > 0.0) {
            gl_Position = CULLED;
            return;
          }
        }

        // Trim the edges that cross the camera plane, which do not project.
        if (perspective) {
          if (start.z >= 0.0 && end.z >= 0.0) {
            gl_Position = CULLED;
            return;
          }
          float a = projectionMatrix[2][2];
          float b = projectionMatrix[3][2];
          // Near plane, for the reversed (a > 0) and standard depth ranges.
          float nearEstimate = (a > 0.0) ? (-b / (1.0 + a)) : (-0.5 * b / a);
          if (start.z < 0.0 && end.z >= 0.0) {
            end.xyz = mix(start.xyz, end.xyz, (nearEstimate - start.z) / (end.z - start.z));
          } else if (end.z < 0.0 && start.z >= 0.0) {
            start.xyz = mix(end.xyz, start.xyz, (nearEstimate - end.z) / (start.z - end.z));
          }
        }

        vec4 clipStart = projectionMatrix * start;
        vec4 clipEnd = projectionMatrix * end;
        float aspect = resolution.x / resolution.y;
        vec2 dir = clipEnd.xy / clipEnd.w - clipStart.xy / clipStart.w;
        dir.x *= aspect;
        float len = length(dir);
        dir = len > 1e-9 ? dir / len : vec2(1.0, 0.0);

        // Sideways by half the width, and past the end points by as much, so
        // the lines meeting at a corner close it.
        vec2 offset = vec2(dir.y, -dir.x) * position.x
          + dir * (position.y * 2.0 - 1.0);
        offset.x /= aspect;
        offset *= linewidth / resolution.y;

        bool atStart = position.y < 0.5;
        vec4 clip = atStart ? clipStart : clipEnd;
        clip.xy += offset * clip.w;

        vec4 view = atStart ? start : end;
        vec4 biased = projectionMatrix * vec4(view.xyz * (1.0 - DEPTH_BIAS), 1.0);
        clip.z = biased.z / biased.w * clip.w;
        gl_Position = clip;
      }`,
    fragmentShader: /* glsl */ `
      uniform vec3 diffuse;
      void main() {
        gl_FragColor = vec4(diffuse, 1.0);
        #include <colorspace_fragment>
      }`,
  });
}

// The lines are visual only: picking goes through the mesh itself.
const noopRaycast = () => undefined;
const scratchSize = new THREE.Vector2();

/**
 * Edge lines of a mesh for the technical render: creases, open borders and
 * silhouettes. Renders nothing unless `configure_technical_render()` enabled
 * the edges. Place it inside (or with the same transform as) the mesh.
 *
 * @param revision Change it when the content of `geometry` was modified in
 * place, to recompute the edges.
 */
export function TechnicalEdges(
  props: {
    geometry: THREE.BufferGeometry;
    revision?: number;
  } & Pick<
    React.ComponentProps<"mesh">,
    "matrix" | "matrixAutoUpdate" | "scale" | "rotation" | "position"
  >,
) {
  const viewer = React.useContext(ViewerContext)!;
  const enabled = viewer.useEnvironment((state) => state.technicalRender.edges);
  if (!enabled) return null;
  return <TechnicalEdgesInner {...props} />;
}

function TechnicalEdgesInner({
  geometry,
  revision,
  ...meshProps
}: React.ComponentProps<typeof TechnicalEdges>) {
  const viewer = React.useContext(ViewerContext)!;
  const cfg = viewer.useEnvironment((state) => state.technicalRender);

  const edgeGeometry = React.useMemo(
    () =>
      buildTechnicalEdgeGeometry(geometry, cfg.crease_angle, cfg.silhouettes),
    // `revision` stands for the content of the geometry.
    [geometry, revision, cfg.crease_angle, cfg.silhouettes],
  );
  React.useEffect(() => () => edgeGeometry.dispose(), [edgeGeometry]);

  const material = React.useMemo(createEdgeMaterial, []);
  React.useEffect(() => () => material.dispose(), [material]);
  const [r, g, b] = cfg.edge_color;
  React.useMemo(() => {
    material.uniforms.diffuse.value.setRGB(
      r / 255,
      g / 255,
      b / 255,
      THREE.SRGBColorSpace,
    );
  }, [material, r, g, b]);

  const width = cfg.edge_width;
  const onBeforeRender = React.useCallback(
    (renderer: THREE.WebGLRenderer) => {
      // The lines are sized in pixels of the buffer being drawn.
      const target = renderer.getRenderTarget();
      if (target !== null) scratchSize.set(target.width, target.height);
      else renderer.getDrawingBufferSize(scratchSize);
      material.uniforms.resolution.value.copy(scratchSize);
      material.uniforms.linewidth.value = width * renderer.getPixelRatio();
    },
    [material, width],
  );

  if (edgeGeometry.instanceCount === 0) return null;
  return (
    <mesh
      {...meshProps}
      geometry={edgeGeometry}
      material={material}
      raycast={noopRaycast}
      userData={{ [TECHNICAL_EDGES]: true }}
      onBeforeRender={onBeforeRender}
    />
  );
}
