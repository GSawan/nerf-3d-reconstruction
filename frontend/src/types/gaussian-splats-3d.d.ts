declare module '@mkkellogg/gaussian-splats-3d' {
  import type * as THREE from 'three';

  export const SceneFormat: {
    readonly Splat: number;
    readonly KSplat: number;
    readonly Ply: number;
    readonly Spz: number;
  };

  export const RenderMode: {
    readonly Always: number;
    readonly OnChange: number;
    readonly Never: number;
  };

  export const SceneRevealMode: {
    readonly Default: number;
    readonly Gradual: number;
    readonly Instant: number;
  };

  export const LogLevel: {
    readonly None: number;
    readonly Error: number;
    readonly Warning: number;
    readonly Info: number;
    readonly Debug: number;
  };

  export interface ViewerOptions {
    cameraUp?: [number, number, number];
    initialCameraPosition?: [number, number, number];
    initialCameraLookAt?: [number, number, number];
    rootElement?: HTMLElement;
    selfDrivenMode?: boolean;
    renderer?: THREE.WebGLRenderer;
    camera?: THREE.PerspectiveCamera | THREE.OrthographicCamera;
    useBuiltInControls?: boolean;
    ignoreDevicePixelRatio?: boolean;
    gpuAcceleratedSort?: boolean;
    enableSIMDInSort?: boolean;
    sharedMemoryForWorkers?: boolean;
    integerBasedSort?: boolean;
    renderMode?: number;
    sceneRevealMode?: number;
    logLevel?: number;
    sphericalHarmonicsDegree?: number;
  }

  export interface AddSplatSceneOptions {
    format?: number;
    splatAlphaRemovalThreshold?: number;
    showLoadingUI?: boolean;
    position?: [number, number, number];
    rotation?: [number, number, number, number];
    scale?: [number, number, number];
    progressiveLoad?: boolean;
    onProgress?: (
      percentComplete: number,
      percentCompleteLabel: string,
      loaderStatus: number
    ) => void;
  }

  export interface OrbitControlsLike {
    target: THREE.Vector3;
    enableDamping: boolean;
    dampingFactor: number;
    minDistance?: number;
    maxDistance?: number;
    update: () => void;
    dispose?: () => void;
  }

  export interface SplatMeshLike {
    getSplatCount: () => number;
    computeBoundingBox: (applySceneTransforms?: boolean, sceneIndex?: number) => THREE.Box3;
  }

  export class Viewer {
    constructor(options?: ViewerOptions);
    camera: THREE.PerspectiveCamera | THREE.OrthographicCamera | null;
    controls: OrbitControlsLike | null;
    splatMesh: SplatMeshLike;
    addSplatScene(path: string, options?: AddSplatSceneOptions): Promise<void>;
    start(): void;
    stop(): void;
    forceRenderNextFrame(): void;
    dispose(): Promise<void>;
  }
}
