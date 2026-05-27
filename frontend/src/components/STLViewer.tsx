import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three-stdlib";
import { STLLoader } from "three-stdlib";

interface Props {
  url: string;
}

/** three.js viewer for STL files. Rebuilds the scene whenever `url` changes. */
export function STLViewer({ url }: Props) {
  const mountRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = mountRef.current;
    if (!el || !url) return;

    const w = el.clientWidth;
    const h = el.clientHeight;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x101418);

    const camera = new THREE.PerspectiveCamera(40, w / h, 0.1, 5000);
    camera.position.set(120, 100, 140);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(w, h);
    renderer.setPixelRatio(window.devicePixelRatio);
    el.innerHTML = "";
    el.appendChild(renderer.domElement);

    scene.add(new THREE.AmbientLight(0xffffff, 0.65));
    const key = new THREE.DirectionalLight(0xffffff, 0.85);
    key.position.set(1, 1, 1);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xa9c1ff, 0.35);
    fill.position.set(-1, 0.5, -1);
    scene.add(fill);

    const grid = new THREE.GridHelper(1000, 50, 0x223044, 0x1a2230);
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.5;
    scene.add(grid);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;

    let mesh: THREE.Mesh | null = null;

    new STLLoader().load(
      url,
      (geom) => {
        geom.computeVertexNormals();
        geom.center();
        const mat = new THREE.MeshStandardMaterial({
          color: 0xeed987,
          metalness: 0.05,
          roughness: 0.55,
          flatShading: true,
        });
        mesh = new THREE.Mesh(geom, mat);
        scene.add(mesh);

        const box = new THREE.Box3().setFromObject(mesh);
        const size = box.getSize(new THREE.Vector3()).length();
        const dist = size * 1.6 || 100;
        camera.position.set(dist, dist * 0.8, dist);
        camera.near = Math.max(0.1, size / 1000);
        camera.far = size * 100;
        camera.updateProjectionMatrix();
        controls.target.set(0, 0, 0);
        controls.update();

        // adjust grid scale roughly to model
        grid.scale.setScalar(Math.max(1, size / 100));
      },
      undefined,
      (err) => console.error("STL load failed", err),
    );

    let raf = 0;
    const tick = () => {
      controls.update();
      renderer.render(scene, camera);
      raf = requestAnimationFrame(tick);
    };
    tick();

    const handleResize = () => {
      if (!el) return;
      const w = el.clientWidth, h = el.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", handleResize);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", handleResize);
      controls.dispose();
      if (mesh) {
        scene.remove(mesh);
        mesh.geometry.dispose();
        (mesh.material as THREE.Material).dispose();
      }
      renderer.dispose();
    };
  }, [url]);

  return <div ref={mountRef} style={{ width: "100%", height: "100%" }} />;
}
