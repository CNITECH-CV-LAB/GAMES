import * as THREE from "./vendor/three.module.js";
import { GLTFLoader } from "./vendor/GLTFLoader.js";
import { OrbitControls } from "./vendor/OrbitControls.js";

export async function inspectModel(host, url, room, selectObject) {
  const { scene: model, animations } = await new GLTFLoader().loadAsync(url);
  if (!host.isConnected) return;
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  const canvas = renderer.domElement;
  canvas.className = "model-canvas";
  host.append(canvas);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(room ? 0x263441 : 0xe9eeea);
  scene.add(model, new THREE.HemisphereLight(0xffffff, 0xb3aba4, 2.2));
  const key = new THREE.DirectionalLight(0xffffff, 2.5);
  key.position.set(3, 5, 4);
  scene.add(key);
  const bounds = new THREE.Box3().setFromObject(model);
  const center = bounds.getCenter(new THREE.Vector3());
  const extent = Math.max(bounds.getSize(new THREE.Vector3()).length(), 0.01);
  const camera = new THREE.PerspectiveCamera(40, 1, extent / 500, extent * 25);
  camera.position.copy(center).addScaledVector(new THREE.Vector3(1, 0.8, 1).normalize(), extent * 1.55);
  const controls = new OrbitControls(camera, canvas);
  controls.target.copy(center);
  controls.update();
  const resize = new ResizeObserver(() => {
    if (!canvas.clientWidth || !canvas.clientHeight) return;
    renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
    camera.aspect = canvas.clientWidth / canvas.clientHeight;
    camera.updateProjectionMatrix();
  });
  resize.observe(canvas);
  function toggle(label, update) {
    const btn = document.createElement("button");
    btn.textContent = label;
    btn.onclick = () => btn.textContent = update();
    host.append(btn);
  }
  let playing = false;
  const mixer = new THREE.AnimationMixer(model);
  if (animations.length) {
    for (const clip of animations) mixer.clipAction(clip).play();
    toggle("Play articulation", () => {
      playing = !playing;
      return playing ? "Pause articulation" : "Play articulation";
    });
  }
  if (room) {
    let visible = true;
    toggle("Hide structure", () => {
      visible = !visible;
      model.traverse(node => {
        if (/^(Wall|Floor|Ceiling)\d+$/.test(node.name)) node.visible = visible;
      });
      return visible ? "Hide structure" : "Show structure";
    });
    let down;
    canvas.onpointerdown = e => down = [e.clientX, e.clientY];
    canvas.onpointerup = e => {
      if (!down || Math.hypot(e.clientX-down[0],e.clientY-down[1])>4) return;
      const rect=canvas.getBoundingClientRect(), ray=new THREE.Raycaster();
      ray.setFromCamera(new THREE.Vector2(2*(e.clientX-rect.left)/rect.width-1,1-2*(e.clientY-rect.top)/rect.height), camera);
      for (const hit of ray.intersectObject(model,true)) {
        let node=hit.object, id, shown=true;
        while(node) { shown=shown && node.visible; id ||= node.userData.room_id; node=node.parent; }
        if (!shown) continue;
        if(id) selectObject(String(id));
        break;
      }
    };
  }
  const clock = new THREE.Clock();
  renderer.setAnimationLoop(() => {
    if (!canvas.isConnected) {
      renderer.setAnimationLoop(null);
      resize.disconnect(); controls.dispose();
      model.traverse(node => {
        node.geometry?.dispose();
        for (const mat of [node.material].flat().filter(Boolean)) {
          for(const value of Object.values(mat)) if(value?.isTexture) value.dispose();
          mat.dispose();
        }
      });
      renderer.dispose(); renderer.forceContextLoss();
      return;
    }
    const dt = clock.getDelta();
    if (playing) mixer.update(dt);
    renderer.render(scene, camera);
  });
}
