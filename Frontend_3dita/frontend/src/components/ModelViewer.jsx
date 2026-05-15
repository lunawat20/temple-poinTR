import { useEffect, useRef } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { DoubleSide } from "three";
import MandalaSpinner from "./MandalaSpinner";
import { useModelLoader } from "../hooks/useModelLoader";

const MAX_RENDERED_POINTS = 900000;
const POINT_SIZE = 0.0085;

function PointMesh({ geometry, mode, hasVertexColors }) {
  const color = hasVertexColors
    ? "#FFFFFF"
    : mode === "before"
      ? "#B8860B"
      : "#FF6B35";

  if (!geometry) {
    return null;
  }

  return (
    <points geometry={geometry}>
      <pointsMaterial
        color={color}
        size={POINT_SIZE}
        sizeAttenuation={true}
        transparent={true}
        opacity={0.95}
        alphaTest={0.02}
        vertexColors={hasVertexColors}
      />
    </points>
  );
}

function SurfaceMesh({ geometry, mode, hasVertexColors }) {
  const color = hasVertexColors
    ? "#FFFFFF"
    : mode === "before"
      ? "#D8B25F"
      : "#E2C48A";

  if (!geometry) {
    return null;
  }

  return (
    <mesh geometry={geometry} castShadow receiveShadow>
      <meshStandardMaterial
        color={color}
        roughness={0.74}
        metalness={0.03}
        flatShading={false}
        vertexColors={hasVertexColors}
        side={DoubleSide}
      />
    </mesh>
  );
}

function ModelScene({ geometry, mode, hasVertexColors, isMesh }) {
  const controlsRef = useRef(null);
  const { camera } = useThree();

  useEffect(() => {
    const controls = controlsRef.current;

    if (!controls || !geometry) {
      return;
    }

    geometry.center();
    geometry.computeBoundingSphere();

    const radius = Math.max(geometry.boundingSphere?.radius || 1, 0.001);
    const center = geometry.boundingSphere?.center;

    camera.position.set(center.x, center.y, center.z + radius * 3.5);
    controls.target.set(center.x, center.y, center.z);
    controls.update();
  }, [camera, geometry]);

  return (
    <>
      <color attach="background" args={["#1A0A2E"]} />
      <ambientLight color="#FFF8F0" intensity={1.1} />
      <hemisphereLight args={["#fff6dd", "#3b1e12", 0.85]} />
      <directionalLight position={[6, 8, 5]} intensity={1.5} castShadow />
      <directionalLight position={[-6, 4, -7]} intensity={1.05} color="#ffddb0" />
      <directionalLight position={[0, -3, -8]} intensity={0.55} color="#f5c98a" />
      {isMesh ? (
        <SurfaceMesh geometry={geometry} mode={mode} hasVertexColors={hasVertexColors} />
      ) : (
        <PointMesh geometry={geometry} mode={mode} hasVertexColors={hasVertexColors} />
      )}
      <OrbitControls ref={controlsRef} enableDamping dampingFactor={0.05} />
    </>
  );
}

export default function ModelViewer({
  url,
  mode,
  isLoading: externalLoading = false,
}) {
  const {
    geometry,
    isLoading,
    error,
    pointCount,
    renderedPointCount,
    hasVertexColors,
    isMesh,
  } = useModelLoader(
    url,
    MAX_RENDERED_POINTS,
  );
  const showLoading = externalLoading || isLoading;

  if (showLoading) {
    return <MandalaSpinner />;
  }

  if (error) {
    return (
      <div
        style={{
          display: "flex",
          minHeight: "320px",
          alignItems: "center",
          justifyContent: "center",
          background: "#1A0A2E",
          color: "#FF6B35",
          fontFamily: "Georgia, serif",
          fontSize: "16px",
          lineHeight: 1.6,
          padding: "24px",
          textAlign: "center",
        }}
      >
        {error.message || "Unable to load this model."}
      </div>
    );
  }

  if (!geometry) {
    return (
      <div
        style={{
          display: "flex",
          minHeight: "320px",
          alignItems: "center",
          justifyContent: "center",
          background: "#1A0A2E",
          color: "#B8860B",
          fontFamily: "Georgia, serif",
          fontSize: "16px",
        }}
      >
        No model loaded.
      </div>
    );
  }

  return (
    <div style={{ position: "relative", width: "100%", height: "100%" }}>
      <Canvas dpr={[1, 2]} camera={{ position: [0, 0, 3], fov: 60 }}>
        <ModelScene
          geometry={geometry}
          mode={mode}
          hasVertexColors={hasVertexColors}
          isMesh={isMesh}
        />
      </Canvas>
      <div
        style={{
          position: "absolute",
          right: "12px",
          bottom: "12px",
          border: "1px solid #B8860B",
          background: "#1A0A2E",
          opacity: 0.78,
          color: "#B8860B",
          fontFamily: '"Courier New", monospace',
          fontSize: "14px",
          padding: "6px 12px",
          pointerEvents: "none",
        }}
      >
        {isMesh ? "mesh" : "points"} · {renderedPointCount.toLocaleString()} / {pointCount.toLocaleString()}
      </div>
    </div>
  );
}
