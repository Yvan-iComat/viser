import { useFrame, useThree } from "@react-three/fiber";
import React from "react";
import * as THREE from "three";
import { GTAOPass } from "three/examples/jsm/postprocessing/GTAOPass.js";
import {
  FullScreenQuad,
  Pass,
} from "three/examples/jsm/postprocessing/Pass.js";
import { ViewerContext } from "./ViewerContext";
import { TECHNICAL_EDGES } from "./utils/technicalEdges";
import { EXCLUDE_FROM_BOUNDS, computeSceneBounds } from "./utils/sceneBounds";

/** Time the camera must stay at rest before the ambient occlusion is drawn.
 * While it moves the frames are plain renders, at no extra cost. */
const SETTLE_DELAY_MS = 250;
/** Largest number of pixels of the normal and depth buffer. */
const MAX_PIXELS = 2.5e6;
/** Resolution of the ambient occlusion relative to that buffer: it is a soft
 * effect, a quarter of the pixels (with the denoise pass) is enough. */
const AO_SCALE = 0.5;
/** Samples of the ambient occlusion and of its denoise filter. */
const AO_SAMPLES = 16;
/** Period at which the ground plane is re-fitted under the scene content. */
const GROUND_REFIT_PERIOD_MS = 1000;

/** Marker in `userData` of the ground plane. */
const TECHNICAL_GROUND = "viserTechnicalGround";

/**
 * Multiplies the frame on the canvas by the ambient occlusion. The canvas is
 * transparent where nothing is drawn (the page shows through, premultiplied
 * alpha), so darkening it there means raising its alpha: for an occlusion
 * `ao`, color' = color * ao and alpha' = alpha * ao + (1 - ao).
 */
function createAoBlendMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      tDiffuse: { value: null as THREE.Texture | null },
      intensity: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: /* glsl */ `
      uniform sampler2D tDiffuse;
      uniform float intensity;
      varying vec2 vUv;
      void main() {
        float ao = texture2D(tDiffuse, vUv).r;
        // Intensities above 1 deepen the occlusion.
        ao = clamp(1.0 - intensity * (1.0 - ao), 0.0, 1.0);
        gl_FragColor = vec4(vec3(ao), 1.0 - ao);
      }`,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    toneMapped: false,
    blending: THREE.CustomBlending,
    blendEquation: THREE.AddEquation,
    blendSrc: THREE.ZeroFactor,
    blendDst: THREE.SrcColorFactor,
    blendEquationAlpha: THREE.AddEquation,
    blendSrcAlpha: THREE.OneFactor,
    blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
  });
}

/** Whether an object takes part in the ambient occlusion: opaque surfaces
 * only. Lines, points, sprites, the technical edges, shadow receivers,
 * helpers with custom shaders and batched meshes (which need their own
 * material to place the instances) are left out. Containers are kept. */
function inAmbientOcclusion(o: THREE.Object3D): boolean {
  // The ground occludes what stands on it, and is shaded around it.
  if (o.userData[TECHNICAL_GROUND]) return true;
  if (o.userData[EXCLUDE_FROM_BOUNDS] || o.userData[TECHNICAL_EDGES])
    return false;
  const mesh = o as THREE.Mesh;
  if (mesh.isMesh !== true) {
    return !(
      (o as THREE.Line).isLine === true ||
      (o as THREE.Points).isPoints === true ||
      (o as THREE.Sprite).isSprite === true
    );
  }
  if ((o as { isInstancedMesh2?: boolean }).isInstancedMesh2 === true)
    return false;
  const material = mesh.material as THREE.MeshStandardMaterial;
  if (Array.isArray(material) || material === undefined) return false;
  return (
    material.visible &&
    !material.transparent &&
    !material.wireframe &&
    (material.isMeshStandardMaterial === true ||
      (material as unknown as THREE.MeshToonMaterial).isMeshToonMaterial ===
        true ||
      (material as unknown as THREE.MeshBasicMaterial).isMeshBasicMaterial ===
        true)
  );
}

/** Renders the view-space normals and the depth of the surfaces, for the
 * ambient occlusion. The shadow maps are not drawn a second time. */
class GBufferPass extends Pass {
  readonly target: THREE.WebGLRenderTarget;
  scene: THREE.Scene | null = null;
  camera: THREE.Camera | null = null;
  private readonly material: THREE.MeshNormalMaterial;
  private readonly hidden: THREE.Object3D[] = [];
  private readonly clearColor = new THREE.Color();

  constructor() {
    super();
    // Reversed depth buffer: the depth needs a float format.
    const depthTexture = new THREE.DepthTexture(1, 1);
    depthTexture.format = THREE.DepthFormat;
    depthTexture.type = THREE.FloatType;
    this.target = new THREE.WebGLRenderTarget(1, 1, {
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      type: THREE.HalfFloatType,
      depthTexture,
    });
    this.material = new THREE.MeshNormalMaterial({ side: THREE.DoubleSide });
    this.needsSwap = false;
  }

  setSize(width: number, height: number) {
    this.target.setSize(width, height);
  }

  render(renderer: THREE.WebGLRenderer) {
    const scene = this.scene;
    const camera = this.camera;
    if (scene === null || camera === null) return;
    scene.traverseVisible((o) => {
      if (!inAmbientOcclusion(o)) {
        o.visible = false;
        this.hidden.push(o);
      }
    });

    const background = scene.background;
    renderer.getClearColor(this.clearColor);
    const clearAlpha = renderer.getClearAlpha();
    const autoClear = renderer.autoClear;
    const shadowAutoUpdate = renderer.shadowMap.autoUpdate;
    try {
      scene.background = null;
      scene.overrideMaterial = this.material;
      renderer.shadowMap.autoUpdate = false;
      renderer.autoClear = false;
      renderer.setRenderTarget(this.target);
      renderer.setClearColor(0x7777ff, 1);
      renderer.clear();
      renderer.render(scene, camera);
    } finally {
      renderer.setClearColor(this.clearColor, clearAlpha);
      renderer.autoClear = autoClear;
      renderer.shadowMap.autoUpdate = shadowAutoUpdate;
      scene.overrideMaterial = null;
      scene.background = background;
      for (const o of this.hidden) o.visible = true;
      this.hidden.length = 0;
    }
  }

  dispose() {
    this.target.depthTexture?.dispose();
    this.target.dispose();
    this.material.dispose();
  }
}

/**
 * Technical (CAD-like) render, configured by `configure_technical_render()`.
 *
 * The edges are drawn by the meshes themselves (see `TechnicalEdges`). This
 * component adds the two scene-wide parts:
 * - a ground plane that only receives the default light's shadow, and the
 *   ambient occlusion of what stands on it;
 * - ambient occlusion, multiplied over the frame once it is drawn. It wraps
 *   `gl.render` while enabled, but only acts once the camera has been at
 *   rest for a moment: every frame drawn while navigating is a plain render.
 *   Captures (`get_render()`) use their own camera and do not get it.
 */
export function TechnicalRender() {
  const viewer = React.useContext(ViewerContext)!;
  const cfg = viewer.useEnvironment((state) => state.technicalRender);
  const gl = useThree((state) => state.gl);
  const scene = useThree((state) => state.scene);
  const plane = React.useRef<THREE.Mesh>(null);
  const lastFitTime = React.useRef(0);

  // Keep the ground plane under the scene content (in Three.js world frame,
  // where +Y is up). The plane is itself excluded from the bounds.
  useFrame(() => {
    const mesh = plane.current;
    if (mesh === null) return;
    const now = performance.now();
    if (now - lastFitTime.current < GROUND_REFIT_PERIOD_MS) return;
    lastFitTime.current = now;
    const box = computeSceneBounds(scene);
    mesh.visible = !box.isEmpty();
    if (box.isEmpty()) return;
    const size = box.getSize(new THREE.Vector3());
    mesh.position.set(
      (box.min.x + box.max.x) / 2,
      box.min.y - 1e-3 * Math.max(size.x, size.y, size.z),
      (box.min.z + box.max.z) / 2,
    );
    mesh.scale.setScalar(Math.max(size.x, size.y, size.z, 1e-3) * 6);
  });

  // The parameters are read at render time: changing them does not rebuild
  // the pipeline.
  const aoParams = React.useRef(cfg);
  aoParams.current = cfg;

  const aoEnabled = cfg.ambient_occlusion;
  React.useEffect(() => {
    if (!aoEnabled) return;

    const placeholderCamera = new THREE.PerspectiveCamera();
    const gbuffer = new GBufferPass();
    const gtao = new GTAOPass(new THREE.Scene(), placeholderCamera);
    const gtaoInternals = gtao as unknown as {
      // The pass made its own G-buffer target before being handed ours.
      normalRenderTarget: THREE.WebGLRenderTarget;
      // Denoised ambient occlusion.
      pdRenderTarget: THREE.WebGLRenderTarget;
    };
    const gtaoOwnTarget = gtaoInternals.normalRenderTarget;
    gtao.setGBuffer(gbuffer.target.depthTexture!, gbuffer.target.texture);
    gtao.updateGtaoMaterial({ samples: AO_SAMPLES });
    // A wide denoise: the occlusion is meant as a soft, grain-free shading.
    gtao.updatePdMaterial({ samples: AO_SAMPLES, rings: 3, radius: 12 });
    // Only compute the ambient occlusion: it is blended below.
    gtao.output = GTAOPass.OUTPUT.Off;
    const blendMaterial = createAoBlendMaterial();
    const blendQuad = new FullScreenQuad(blendMaterial);

    const originalRender = gl.render;
    let busy = false;
    let lastMoveTime = performance.now();
    let lastKey = "";
    const lastView = new THREE.Matrix4();
    const lastProjection = new THREE.Matrix4();
    const size = new THREE.Vector2();
    gl.render = (s: THREE.Object3D, camera: THREE.Camera) => {
      // The frame itself is always the plain render: lines and surfaces
      // look the same with and without the ambient occlusion.
      originalRender.call(gl, s, camera);

      // Only the canvas gets the ambient occlusion, not the renders of the
      // passes below nor the renders into a target (environment maps).
      if (
        busy ||
        gl.getRenderTarget() !== null ||
        (s as THREE.Scene).isScene !== true
      )
        return;

      const now = performance.now();
      if (
        !lastView.equals(camera.matrixWorld) ||
        !lastProjection.equals(camera.projectionMatrix)
      ) {
        lastView.copy(camera.matrixWorld);
        lastProjection.copy(camera.projectionMatrix);
        lastMoveTime = now;
      }
      if (now - lastMoveTime < SETTLE_DELAY_MS) return;

      busy = true;
      const autoClear = gl.autoClear;
      try {
        gl.getDrawingBufferSize(size);
        // Capped number of pixels: the cost of every pass follows it.
        const scale = Math.min(
          1,
          Math.sqrt(MAX_PIXELS / Math.max(size.x * size.y, 1)),
        );
        const width = Math.max(1, Math.round(size.x * scale));
        const height = Math.max(1, Math.round(size.y * scale));
        const key = `${width}x${height}`;
        if (key !== lastKey) {
          lastKey = key;
          gbuffer.setSize(width, height);
          gtao.setSize(
            Math.max(1, Math.round(width * AO_SCALE)),
            Math.max(1, Math.round(height * AO_SCALE)),
          );
        }
        const params = aoParams.current;
        gtao.updateGtaoMaterial({ radius: params.ao_radius });
        gbuffer.scene = gtao.scene = s as THREE.Scene;
        gbuffer.camera = gtao.camera = camera;
        gbuffer.render(gl);
        gtao.render(
          gl,
          null as unknown as THREE.WebGLRenderTarget,
          null as unknown as THREE.WebGLRenderTarget,
          0,
          false,
        );

        // Multiply the frame on the canvas by the ambient occlusion.
        blendMaterial.uniforms.intensity.value = params.ao_intensity;
        blendMaterial.uniforms.tDiffuse.value =
          gtaoInternals.pdRenderTarget.texture;
        gl.setRenderTarget(null);
        gl.autoClear = false;
        blendQuad.render(gl);
      } finally {
        gl.setRenderTarget(null);
        gl.autoClear = autoClear;
        busy = false;
      }
    };
    return () => {
      gl.render = originalRender;
      blendQuad.dispose();
      blendMaterial.dispose();
      gbuffer.dispose();
      gtaoOwnTarget.depthTexture?.dispose();
      gtaoOwnTarget.dispose();
      gtao.dispose();
    };
  }, [gl, aoEnabled]);

  // The ground also takes part in the ambient occlusion: without the shadow
  // it is still there, drawing nothing.
  if (!cfg.ground_shadow && !cfg.ambient_occlusion) return null;
  return (
    <mesh
      ref={plane}
      rotation-x={-Math.PI / 2}
      receiveShadow
      visible={false}
      userData={{ [EXCLUDE_FROM_BOUNDS]: true, [TECHNICAL_GROUND]: true }}
    >
      <planeGeometry args={[1, 1]} />
      <shadowMaterial
        transparent
        depthWrite={false}
        opacity={cfg.ground_shadow ? cfg.ground_shadow_opacity : 0}
      />
    </mesh>
  );
}
