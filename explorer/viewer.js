import * as THREE from '../assets/articulation/vendor/three.module.js';
import {RoomEnvironment} from '../assets/articulation/vendor/RoomEnvironment.js';
import {loadNativeSurfaces,createSurfaceLibrary,createNativeMesh,createPhotoSurface} from './native-surfaces.js?v=room-appearance3';
import {bindJointParts,createJointPose} from './animate_scene_joints.js?v=joints1';
import {OrbitControls} from '../assets/articulation/vendor/OrbitControls.js';

const $=id=>document.getElementById(id);
const temp=new THREE.Vector3();
const nameOf=id=>id.replace(/^__mesh__:/,'').replace(/^completion_/,'').replace(/_/g,' ').replace(/([a-z0-9])([A-Z])/g,'$1 $2').replace(/([a-zA-Z])(\d+)/g,'$1 $2').replace(/^./,s=>s.toUpperCase());
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const nextFrame=()=>new Promise(resolve=>requestAnimationFrame(resolve));
function create(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!=null)n.textContent=text;return n}
function hashAngle(s){let h=2166136261;for (const char of s)h=Math.imul(h^char.charCodeAt(0),16777619);return (h>>>0)/4294967296*Math.PI*2}
function readableRelation(node,label){
  if(!node?.parent_id)return '';
  const part=node.completion?.support_part;
  return (node.relation==='attached'?'Attached to ':'Supported by ')+label(node.parent_id)+(part&&part!==node.parent_id?' · '+nameOf(part):'');
}

// 读取显示级网格及正式场景图。坐标为 Blender 世界 Z-up 米，偏移量是字节，
// count 对位置/颜色指分量数。兼容静态主机已解 gzip 的响应；不依赖内部素材服务器。
async function readScene(id,signal){
  const root='../assets/rooms/'+id+'/';
  const revisions={room_0:'cushions3',b20a261fdf:'individuals2','39f36da05b':'individuals2','67d702f2e8':'individuals2'};
  const version='?v='+(revisions[id]||'native20261127');
  const bundledRevision=id==='67d702f2e8';
  async function json(name,revision=version){const r=await fetch(root+name+revision,{signal});if(!r.ok)throw Error(name+': '+r.status);return r.json();}
  const [g,v,l,display,joints]=await Promise.all([
    json('graph.json'),json('viewer.json'),json('lighting.json','?v=room-appearance3'),
    json('display-hierarchy.json',bundledRevision?version:'?v=tree1'),json('joints.json',bundledRevision?version:'?v=joints1')
  ]);
  if(display.scene!==id||display.graph_sha256!==g.graph_sha256||display.candidate_sha256!==g.candidate_sha256)throw Error('Scene hierarchy source mismatch');
  // 实验场景图保留物体的支撑/安装边；补入最终房间脚本中属于同一摆位的显示网格。
  // 所有子列表由唯一父边重建，树、平移和显隐共用该图，来源不匹配时中止载入。
  const nodes=new Map(g.nodes.map(n=>[n.id,{...n,children:[]}]));
  for(const [key,entry] of Object.entries(display.nodes)){
    nodes.set(key,{...nodes.get(key),...entry,id:key,children:[]});
  }
  for(const n of nodes.values()){
    if(!n.parent_id)continue;
    const parent=nodes.get(n.parent_id);if(!parent)throw Error('Missing parent for '+n.id);
    parent.children.push(n.id);
  }
  for(const mesh of v.meshes)if(!nodes.has(mesh.node_id))throw Error('Missing hierarchy node '+mesh.node_id);
  g.nodes=[...nodes.values()];
  if(g.scene!==id||v.scene!==id||g.graph_sha256!==v.graph_sha256||g.candidate_sha256!==v.candidate_sha256||l.source_sha256!==v.candidate_sha256)throw Error('Scene metadata mismatch');
  if(joints.scene!==id||joints.candidate_sha256!==v.candidate_sha256)throw Error('Joint source mismatch');
  const native=await loadNativeSurfaces('../assets/surfaces/'+id+'/',version,signal);
  if(native.doc.candidate_sha256!==v.candidate_sha256||native.doc.scene!==id||native.doc.display_placement_revision!==v.web_placement_corrections?.revision){native.close();throw Error('Native surface source mismatch');}
  return {g,v,l,native,joints};
}

// 打开页面只读入选中场景；切换场景时使旧下载失效，并回收上一套 GPU 缓冲。
// 独立物体的位置编辑、显示开关和展开状态仅存在当前查看器内存中。
export async function startExplorer({icon,getRoom,setTitle,bindSelection}){
  THREE.Object3D.DEFAULT_UP.set(0,0,1);
  const renderer=new THREE.WebGLRenderer({antialias:true,alpha:true,powerPreference:'high-performance'});
  renderer.setPixelRatio(Math.min(devicePixelRatio||1,1.65));
  renderer.setClearColor(0,0);renderer.transmissionResolutionScale=.4;
  const canvas=renderer.domElement;canvas.tabIndex=0;canvas.setAttribute('aria-label','Scene model. Drag to orbit, right-drag to pan, scroll to zoom. Select an object to edit its position.');
  $('canvas-host').append(canvas);
  const stage=$('stage'),world=new THREE.Scene(),group=new THREE.Group();
  world.add(group);
  const camera=new THREE.PerspectiveCamera(35,1,.02,1000);camera.up.set(0,0,1);
  const controls=new OrbitControls(camera,canvas);controls.enableDamping=false;controls.zoomSpeed=.85;controls.rotateSpeed=.75;controls.maxPolarAngle=Math.PI*.498;controls.minPolarAngle=.08;controls.screenSpacePanning=true;
  renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
  const lights=new THREE.Group();world.add(lights);
  let surfaceLibrary=null;
  const pmrem=new THREE.PMREMGenerator(renderer),studio=new RoomEnvironment();
  const environment=pmrem.fromScene(studio,.04);studio.dispose();pmrem.dispose();
  world.environment=environment.texture;world.environmentIntensity=.39;
  renderer.toneMapping=THREE.AgXToneMapping;renderer.toneMappingExposure=1.05;
  function setRoomLights(data){
    const bg=data.world.backgrounds[0],sky=new THREE.Color().fromArray(bg.Color);
    const hemi=new THREE.HemisphereLight(sky,new THREE.Color(.45,.40,.35),1.05+.75*bg.Strength);hemi.position.set(0,0,1);lights.add(hemi);
    const entries=data.lights.filter(l=>l.energy>0).sort((a,b)=>b.energy-a.energy);
    const shadowLight=entries.find(l=>l.use_shadow&&l.type!=='POINT'&&l.direction[2]<.7);
    for(let i=0;i<entries.length;i++){
      const l=entries[i],col=new THREE.Color().fromArray(l.color);
      const energy=Math.min(16,l.energy*.035),lamp=l.type==='POINT'?new THREE.PointLight(col,energy):new THREE.SpotLight(col,energy,0,1.35,.88,2);
      lamp.position.fromArray(l.position);lights.add(lamp);
      if(lamp.isSpotLight){lamp.target.position.copy(lamp.position).add(new THREE.Vector3(...l.direction));lights.add(lamp.target);}
      if(l===shadowLight&&lamp.isSpotLight){lamp.castShadow=true;lamp.shadow.mapSize.set(1024,1024);lamp.shadow.normalBias=.018;lamp.shadow.bias=-.0006;lamp.shadow.camera.near=.04;}
    }
  }
  let floorGrid=null,box=null,loading=null,serial=0,state=null,queued=false,spread=0,animation=null,selection=null,activeNav=false,moving=false;
  let objects=new Map(),graph=new Map(),manual=new Map(),opened=new Set(),allMeshes=[],compactTree=matchMedia('(max-width:720px)').matches,treeOpen=!compactTree;
  const center=new THREE.Vector3(),worldBounds=new THREE.Box3(),cameraDir=new THREE.Vector3(),ray=new THREE.Raycaster(),mouse=new THREE.Vector2();
  let explosionScale=.60,span=1,ground=0,structure=true,wallNormals={},dirtyTree=true;
  let pose=null,jointFrame=0,jointProgress=0,jointGoal=0;
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const msg=$('loading').querySelector('span');
  function schedule(){if(queued)return;queued=true;requestAnimationFrame(()=>{queued=false;if(!state)return;cutaway();if(box&&selection)box.setFromObject(objects.get(selection).object);renderer.render(world,camera);});}
  function resize(){
    const w=stage.clientWidth,h=stage.clientHeight;if(!w||!h)return;renderer.setSize(w,h,false);
    const prev=camera.aspect;camera.aspect=w/h;camera.updateProjectionMatrix();
    if(state && (Math.max(prev, w/h)/Math.min(prev, w/h))>1.22 && !activeNav)frame();
    schedule();
  }
  new ResizeObserver(resize).observe(stage);
  controls.addEventListener('change',schedule);
  controls.addEventListener('start',()=>{activeNav=true});
  controls.addEventListener('end',()=>{activeNav=false;dirtyTree=true;schedule()});
  function disposeRoom(){
    for(const o of allMeshes)o.geometry.dispose();
    if(surfaceLibrary){surfaceLibrary.dispose();surfaceLibrary=null;}
    for(const light of lights.children)if(light.isLight)light.dispose();lights.clear();
    allMeshes=[];objects.clear();group.clear();
    if(box){world.remove(box);box.dispose();box=null;}
    if(floorGrid){world.remove(floorGrid);floorGrid.geometry.dispose();floorGrid.material.dispose();floorGrid=null;}
    graph.clear();opened.clear();manual.clear();cameraHiddenWalls.clear();selection=null;
  }
  function setLoading(on){
    $('loading').hidden=!on;$('canvas-host').hidden=on;$('hint').hidden=on;
    $('search').disabled=on;
    $('joints').disabled=on||!pose;
    for(const id of ['treeToggle','shell','explode','spread','reset'])$(id).disabled=on;
  }
  const label=id=>graph.get(id)?.label||nameOf(id);
  const isSurface=node=>['wall','floor','ceiling'].includes(node?.type);
  const ancestors=new Map(),cameraHiddenWalls=new Map();

  // 正式场景图给出的父链决定用户编辑的继承范围。保留只有层级、没有独立网格的节点。
  // 相机切墙及 Structure 开关是展示设置，不能把地板上的家具当成房间外壳一起裁掉。
  function indexAncestors(){
    ancestors.clear();
    for(const node of graph.values()){
      const chain=[],seen=new Set([node.id]);
      let parent=node.parent_id;
      while(parent&&graph.has(parent)){
        if(seen.has(parent))throw Error('Cycle in scene hierarchy: '+node.id);
        seen.add(parent);chain.push(parent);parent=graph.get(parent).parent_id;
      }
      ancestors.set(node.id,chain);
    }
  }
  function hiddenParent(id){
    return ancestors.get(id)?.find(parent=>manual.get(parent)===false);
  }
  // 相机方向和墙法线都在 Blender 世界坐标中。逐墙先计算自动遮挡，再计算整棵子树的最终显隐。
  // 临时手动值仅在与相机意图相反时有效；两者一致就释放，转回原侧时该墙和附件重新自动切换。
  // 外壳关闭时附件可以独立观察，自动裁墙只记录相机方向，不消费手动显隐。
  // 掠过墙面时保留窄滞回区，避免微小转动在边界两侧反复切换。普通物体的手动值不参与释放。
  function cutaway(){
    cameraDir.copy(camera.position).sub(controls.target).normalize();
    for(const [id,normal] of Object.entries(wallNormals)){
      const previous=cameraHiddenWalls.get(id);
      const facing=normal[0]*cameraDir.x+normal[1]*cameraDir.y;
      let threshold=.035;
      if(previous!==undefined)threshold+=previous ? -.015 : .015;
      const hidden=facing>threshold;
      if(previous!==hidden){cameraHiddenWalls.set(id,hidden);dirtyTree=true;}
      if(structure&&manual.get(id)===(!hidden)){manual.delete(id);dirtyTree=true;}
    }
    for(const n of objects.values()){
      const ceilingCut=n.ceiling&&manual.get('Ceiling0')!==true;
      const wallCut=cameraHiddenWalls.get(n.wall)&&manual.get(n.wall)!==true;
      const automaticCut=structure&&(ceilingCut||wallCut);
      n.object.visible=!hiddenParent(n.id)&&(structure||!n.shellSurface)&&(manual.get(n.id)??!automaticCut);
    }
    if(box&&selection)box.visible=objects.get(selection).object.visible;
    if(dirtyTree){dirtyTree=false;updateEyes()}
  }
  function frame(){
    if(!state)return;
    const dir=new THREE.Vector3(...state.v.cutaway.cameraDirection).normalize(),right=new THREE.Vector3().crossVectors(new THREE.Vector3(0,0,1),dir).normalize(),up=new THREE.Vector3().crossVectors(dir,right);
    const ey=Math.tan(THREE.MathUtils.degToRad(camera.fov*.5)),ex=ey*Math.max(.35,camera.aspect);
    let distance=0;
    for(const x of [worldBounds.min.x,worldBounds.max.x])for(const y of [worldBounds.min.y,worldBounds.max.y])for(const z of [worldBounds.min.z,worldBounds.max.z]){
      temp.set(x,y,z).sub(center);
      distance=Math.max(distance,temp.dot(dir)+Math.abs(temp.dot(right))/ex,temp.dot(dir)+Math.abs(temp.dot(up))/ey);
    }
    controls.target.copy(center);camera.position.copy(center).addScaledVector(dir,distance*.99);camera.near=Math.max(.012,span/400);camera.far=span*40;controls.minDistance=span*.16;controls.maxDistance=span*7;
    controls.update();camera.updateMatrixWorld();cutaway();
    // 从装配端点计算真实爆炸端点在同一相机中的投影包络。
    // 只纳入当前可见几何，避免已隐藏的天花板令其余资产过度缩小。
    let maxRatio=1;
    for(const n of objects.values()){
      if(!n.object.visible)continue;
      for(const x of [n.bounds.min.x,n.bounds.max.x])for(const y of [n.bounds.min.y,n.bounds.max.y])for(const z of [n.bounds.min.z,n.bounds.max.z]){
        temp.set(x,y,z).add(n.offset).sub(camera.position);
        const depth=Math.max(-temp.dot(dir),span*.02);
        maxRatio=Math.max(maxRatio,Math.abs(temp.dot(right))/(depth*ex),Math.abs(temp.dot(up))/(depth*ey));
      }
    }
    explosionScale=1/(maxRatio*1.12);camera.zoom=1/(1+spread*(1/explosionScale-1));
    camera.updateProjectionMatrix();dirtyTree=true;schedule();
  }
  function makeOffsets(){
    const size=worldBounds.getSize(new THREE.Vector3());
    for(const n of objects.values()){
      const chain=ancestors.get(n.id)||[],root=graph.get(chain.at(-1)||n.id);
      const node=graph.get(n.id);
      n.wall=root?.type==='wall'?root.id:null;
      n.ceiling=root?.type==='ceiling'||graph.get(n.id)?.cutaway==='ceiling';
      n.shellSurface=isSurface(node);
      n.structure=n.shellSurface||(node.relation==='attached'&&isSurface(graph.get(node.parent_id)));
      const p=n.center.clone().sub(center),theta=hashAngle(n.id);
      const direction=new THREE.Vector3(p.x,p.y,0);
      if(direction.length()<span*.07)direction.set(Math.cos(theta),Math.sin(theta),0);
      direction.normalize();
      n.offset.set(.7*p.x,.7*p.y,0).addScaledVector(direction,span*(.12+.045*(1+Math.sin(theta))));
      n.offset.z=span*(.09+.075*(n.level||1)+.11*(n.center.z-ground)/Math.max(.3,size.z))+.065*span*Math.sin(theta*.9);
      if(n.kind==='floor')n.offset.set(0,0,-.105*span);
      else if(n.kind==='ceiling')n.offset.set(0,0,.42*span);
      else if(n.kind==='wall')n.offset.z=.045*span;
      // 给相邻小物体不同的水平和竖直分量，观察者可连续恢复到各自原坐标。
      if(!n.structure){n.offset.x+=.09*span*Math.cos(theta);n.offset.y+=.09*span*Math.sin(theta);}
    }
  }
  // 场景切换在同一事件内收起旧树和旧画布。资源按请求序号安装，真实的新相机首帧绘制完才揭开画布。
  // 输入是选中的房间 ID；会取消旧请求、回收几何与贴图，并重建本地编辑状态。
  async function load(id){
    const token=++serial;
    if(loading)loading.abort();loading=new AbortController();
    const signal=loading.signal;
    setLoading(true);setTitle(id);msg.textContent='Loading scene…';$('selected').hidden=true;
    resetJoints();pose=null;cancelAnimation();if(drag)endDrag({pointerId:drag.pointer});press=null;
    disposeRoom();state=null;$('tree').replaceChildren();$('count').textContent='';$('percent').textContent='0%';$('spread').value=0;$('explodeLabel').textContent='Explode';
    const sceneData=await readScene(id,signal);
    if(token!==serial){sceneData.native.close();return;}
    msg.textContent='Preparing meshes…';await nextFrame();
    if(token!==serial){sceneData.native.close();return;}
    state=sceneData;structure=true;spread=0;wallNormals=state.v.cutaway.wallNormals;
    surfaceLibrary=createSurfaceLibrary(sceneData.native,renderer,sceneData.l.viewCalibration);setRoomLights(sceneData.l);
    graph=new Map(sceneData.g.nodes.map(n=>[n.id,n]));worldBounds.makeEmpty();
    const meshesById=new Map(sceneData.v.meshes.map(info=>[info.node_id,info]));
    for(const nativeObject of sceneData.native.doc.objects){
      const info=meshesById.get(nativeObject.id);if(!info)throw Error('Missing scene object '+nativeObject.id);
      const mesh=createNativeMesh(nativeObject,sceneData.native,surfaceLibrary,info.kind),geo=mesh.geometry;
      let n=objects.get(info.node_id);
      if(!n){n={id:info.node_id,kind:info.kind,object:new THREE.Group(),bounds:new THREE.Box3(),center:new THREE.Vector3(),offset:new THREE.Vector3(),edit:new THREE.Vector3(),level:graph.get(info.node_id)?.level};objects.set(n.id,n);group.add(n.object);}
      n.bounds.union(geo.boundingBox);worldBounds.union(geo.boundingBox);
      for(const part of bindJointParts(mesh,sceneData.joints.bindings[n.id])){n.object.add(part);allMeshes.push(part);}
      if(nativeObject.photoSurface){
        const layer=createPhotoSurface(n.id,nativeObject.photoSurface,surfaceLibrary);
        n.object.add(layer);allMeshes.push(layer);
      }
    }
    if(Object.keys(sceneData.joints.controllers).length)pose=createJointPose(sceneData.joints.controllers,allMeshes);
    $('joints').title=pose?'Animate movable parts and the objects they support':'No joints with a defined travel range in this scene';
    indexAncestors();
    for(const n of objects.values())n.bounds.getCenter(n.center);
    worldBounds.getCenter(center);ground=worldBounds.min.z;const size=worldBounds.getSize(temp);span=Math.max(size.x,size.y,size.z);makeOffsets();
    floorGrid=new THREE.GridHelper(span*4,44,0x3a5143,0x3a5143);floorGrid.rotation.x=Math.PI*.5;floorGrid.position.set(center.x,center.y,ground-.125*span);floorGrid.material.transparent=true;floorGrid.material.opacity=.22;floorGrid.material.depthWrite=false;world.add(floorGrid);
    $('count').textContent=objects.size+' mesh groups';
    $('search').value='';opened.add('Floor0');setStructure(true);select(null);updateSpread(0);frame();dirtyTree=true;cutaway();renderTree();renderer.render(world,camera);setLoading(false);
  }
  function safeLoad(){
    const id=getRoom(),generation=serial+1;load(id).catch(e=>{if(generation!==serial||e.name==='AbortError')return;msg.textContent='Could not load this scene. Select another room to retry.';console.error(e);});
  }
  function updateSpread(value){
    spread=clamp(value,0,1);camera.zoom=1/(1+spread*(1/explosionScale-1));camera.updateProjectionMatrix();
    updateObjectPositions();
    const percent=Math.round(spread*100);$('percent').textContent=percent+'%';$('spread').value=percent;$('spread').setAttribute('aria-valuetext',percent+' percent separated');
    $('explodeLabel').textContent=spread>.005?'Reassemble':'Explode';dirtyTree=true;schedule();
  }
  function cancelAnimation(){if(animation){cancelAnimationFrame(animation.frame);animation=null;}}
  function animateSpread(goal,finish){
    cancelAnimation();
    if(reduced.matches||Math.abs(spread-goal)<.001){updateSpread(goal);finish?.();return;}
    const start=performance.now(),from=spread,duration=1000*(.5+.5*Math.abs(goal-from));
    const active={goal,frame:0};animation=active;
    function step(now){
      if(animation!==active)return;const t=clamp((now-start)/duration,0,1),s=t*t*(3-2*t);
      updateSpread(from+(goal-from)*s);if(t<1)active.frame=requestAnimationFrame(step);else{animation=null;finish?.()}
    }active.frame=requestAnimationFrame(step);
  }
  function setJointButton(open){
    jointGoal=open?1:0;
    $('joints').setAttribute('aria-pressed',String(open));
    $('jointLabel').textContent=open?'Close joints':'Animate joints';
  }
  function resetJoints(){
    cancelAnimationFrame(jointFrame);jointFrame=0;jointProgress=0;
    pose?.(0);setJointButton(false);
  }
  // 点击从当前姿态向另一端运动，可中途反向。到达端点后停止请求动画帧；
  // 减少动态效果偏好直接显示终态，切换场景及复位均取消旧房间的回调。
  function animateJoints(){
    if(!pose)return;
    cancelAnimationFrame(jointFrame);setJointButton(!jointGoal);
    const from=jointProgress,start=performance.now(),duration=1900*Math.abs(jointGoal-from);
    function step(now){
      const t=reduced.matches||!duration?1:clamp((now-start)/duration,0,1);
      jointProgress=from+(jointGoal-from)*t*t*(3-2*t);
      pose(jointProgress);schedule();
      jointFrame=t<1?requestAnimationFrame(step):0;
    }
    step(start);
  }
  function setStructure(on){
    const changed=structure!==on;
    structure=on;$('shell').setAttribute('aria-pressed',String(on));$('shell').classList.toggle('selected',on);dirtyTree=true;
    if(changed&&state){
      cutaway();
      if(selection&&!objects.get(selection).object.visible)select(null);
    }
    schedule();
  }
  function showTree(on){treeOpen=on;$('sidebar').hidden=!on;$('treeToggle').setAttribute('aria-expanded',String(on));if(on)renderTree();}
  function reset(){
    if(!state)return;
    for(const n of objects.values())n.edit.set(0,0,0);
    resetJoints();manual.clear();cameraHiddenWalls.clear();setStructure(true);select(null);frame();animateSpread(0);renderTree();
  }
  function setMoving(on){
    moving=Boolean(on&&selection);canvas.classList.toggle('moving',moving);$('movement').hidden=!moving;$('move').setAttribute('aria-expanded',String(moving));
    if(moving)for(const field of $('movement').querySelectorAll('input'))field.value=Number(objects.get(selection).edit[field.name].toFixed(3));
  }
  // 网格顶点位于同一米制世界坐标，编辑框存储相对父级的增量。
  // 由自身与祖先的编辑合成最终平移，演示用的爆炸偏移仅在本物体加一次。
  function updateObjectPositions(){
    for(const n of objects.values()){
      const position=n.object.position.copy(n.edit).addScaledVector(n.offset,spread);
      for(const parent of ancestors.get(n.id)||[]){
        const owner=objects.get(parent);
        if(owner)position.add(owner.edit);
      }
    }
    schedule();
  }
  function select(id){
    if(selection){const old=objects.get(selection);if(old)for(const mesh of old.object.children)mesh.material=mesh.userData.normal;}
    if(box){world.remove(box);box.dispose();box=null;}
    selection=id&&objects.has(id)?id:null;setMoving(false);$('selected').hidden=!selection;
    if(selection){
      const n=objects.get(id),node=graph.get(id);
      for(const mesh of n.object.children)mesh.material=mesh.userData.selected;
      box=new THREE.BoxHelper(n.object,0x94efb1);box.material.transparent=true;box.material.opacity=.8;box.material.depthTest=false;box.renderOrder=10;world.add(box);
      $('selectedName').textContent=label(id);$('parentName').textContent=readableRelation(node,label)|| (n.structure?'Room structure':'Independent mesh');
      if(node.type==='wall'||(ancestors.get(id)||[]).some(p=>graph.get(p)?.type==='wall'))opened.add('@walls');
      let p=node?.parent_id;const seen=new Set();while(p&&!seen.has(p)){opened.add(p);seen.add(p);p=graph.get(p)?.parent_id;}
    }
    renderTree();dirtyTree=true;schedule();
  }
  function updateEyes(){
    if(!treeOpen)return;
    for(const eye of $('tree').querySelectorAll('.eye')){
      const id=eye.dataset.id,n=objects.get(id),blockedBy=hiddenParent(id);
      const visible=n?n.object.visible:!blockedBy&&manual.get(id)!==false;
      const title=blockedBy?'Hidden with '+label(blockedBy):!structure&&n?.shellSurface?'Show Structure and '+label(id):(visible?'Hide ':'Show ')+label(id);
      const row=eye.closest('.tree-row');
      const pick=row.querySelector('.pick');
      if(n)pick.disabled=!visible;
      if(eye.title===title&&eye.dataset.on===String(visible))continue;
      eye.disabled=Boolean(blockedBy);eye.dataset.on=String(visible);eye.title=title;
      eye.setAttribute('aria-label',title);eye.setAttribute('aria-pressed',String(visible));
      eye.innerHTML=icon(visible?'eye':'off');row.classList.toggle('off',!visible);
    }
  }
  function toggleVisibility(id){
    if(hiddenParent(id))return;
    const n=objects.get(id);
    const visible=n?n.object.visible:manual.get(id)!==false;
    if(!visible&&n?.shellSurface&&!structure)setStructure(true);
    // 去掉外壳后重新显示附件，只需撤销手动隐藏；恢复外壳时仍由当前视角决定遮挡。
    if(!structure&&!visible)manual.delete(id);
    else manual.set(id,!visible);
    dirtyTree=true;cutaway();
    if(selection&&!objects.get(selection).object.visible)select(null);
    schedule();
  }
  // 从已验证的父边生成树。Walls 仅折叠同级墙面；挂件和支撑物直接列在其父节点下面。
  // 搜索保留命中节点的祖先路径。没有独立网格的父节点仍然参与子树显隐。
  function renderTree(){
    const host=$('tree');host.replaceChildren();if(!treeOpen||!state)return;
    const term=$('search').value.trim().toLowerCase().replace(/[_\s]+/g,'');
    const filter=id=>(label(id)+id).toLowerCase().replace(/[_\s]+/g,'').includes(term);
    const available=new Set(objects.keys());
    for(const id of objects.keys())for(const parent of ancestors.get(id)||[])available.add(parent);
    const visibleNode=id=>available.has(id)&&(!term||filter(id)||graph.get(id).children.some(visibleNode));
    const ordered=ids=>ids.filter(visibleNode).sort((a,b)=>label(a).localeCompare(label(b),'en',{numeric:true}));
    function toggle(id){if(opened.has(id))opened.delete(id);else opened.add(id);renderTree();}
    function branchButton(id,title,children){
      const open=opened.has(id)||Boolean(term),branch=create('button','branch');branch.disabled=!children;
      branch.innerHTML=icon(open?'down':'right');branch.setAttribute('aria-label',(open?'Collapse ':'Expand ')+title);
      branch.setAttribute('aria-expanded',String(open));branch.onclick=()=>toggle(id);return branch;
    }
    function appendNode(parent,id){
      const node=graph.get(id),children=ordered(node.children),open=opened.has(id)||Boolean(term);
      const li=create('li'),row=create('div','tree-row'+(id===selection?' active':''));row.dataset.node=id;
      const branch=branchButton(id,label(id),children.length);
      const pick=create('button','pick',label(id));pick.title=readableRelation(node,label)||label(id);
      pick.onclick=()=>{if(objects.has(id)){select(id);if(compactTree)showTree(false)}else toggle(id);};
      row.append(branch,pick);
      if(children.length)row.append(create('small','child-count',String(children.length)));
      const eye=create('button','eye');eye.dataset.id=id;eye.onclick=()=>toggleVisibility(id);row.append(eye);
      li.append(row);parent.append(li);
      if(!open||!children.length)return;
      const list=create('ul','child-group');li.append(list);
      for(const child of children)appendNode(list,child);
    }
    const roots=ordered(state.g.roots),walls=roots.filter(id=>graph.get(id).type==='wall');
    if(roots.length){
      host.append(create('p','room-root','Room'));
      const ul=create('ul','room-branches');host.append(ul);
      if(walls.length){
        const li=create('li'),row=create('div','tree-row wall-group'),open=opened.has('@walls')||Boolean(term);
        const pick=create('button','pick','Walls');pick.onclick=()=>toggle('@walls');
        row.append(branchButton('@walls','Walls',true),pick,create('small','child-count',String(walls.length)));li.append(row);ul.append(li);
        if(open){const list=create('ul','wall-list');li.append(list);for(const id of walls)appendNode(list,id);}
      }
      for(const id of roots.filter(id=>!walls.includes(id)))appendNode(ul,id);
    }
    const unassigned=ordered([...available].filter(id=>!graph.get(id).parent_id&&!state.g.roots.includes(id)));
    if(unassigned.length){host.append(create('p','tree-group','Unresolved parent'));const list=create('ul');host.append(list);for(const id of unassigned)appendNode(list,id);}
    if(!host.childElementCount)host.append(create('p','empty','No matching objects.'));
    updateEyes();
  }
  let press=null,drag=null;
  function setRay(e){
    const r=canvas.getBoundingClientRect();mouse.set((e.clientX-r.left)*2/r.width-1,1-(e.clientY-r.top)*2/r.height);ray.setFromCamera(mouse,camera);
  }
  function hitId(e){setRay(e);return ray.intersectObjects(allMeshes.filter(m=>m.parent.visible),false)[0]?.object.userData.id||null}
  canvas.addEventListener('pointerdown',e=>{
    press=e.isPrimary&&e.button===0?{x:e.clientX,y:e.clientY}:null;
    if(!press||!state||!moving||hitId(e)!==selection)return;
    const n=objects.get(selection),plane=new THREE.Plane(new THREE.Vector3(0,0,1),-n.center.z-n.object.position.z);
    const start=ray.ray.intersectPlane(plane,new THREE.Vector3());if(!start)return;
    drag={id:selection,pointer:e.pointerId,plane,start,original:n.edit.clone()};press=null;
    controls.enabled=false;canvas.setPointerCapture(e.pointerId);e.stopImmediatePropagation();
  },true);
  canvas.addEventListener('pointermove',e=>{
    if(!drag||drag.pointer!==e.pointerId)return;
    setRay(e);const p=ray.ray.intersectPlane(drag.plane,new THREE.Vector3());if(!p)return;
    const n=objects.get(drag.id);n.edit.copy(drag.original).add(p.sub(drag.start));updateObjectPositions();
    for(const field of $('movement').querySelectorAll('input'))field.value=Number(n.edit[field.name].toFixed(3));
  });
  function endDrag(e){
    if(!drag||drag.pointer!==e.pointerId)return false;drag=null;press=null;controls.enabled=true;
    if(canvas.hasPointerCapture(e.pointerId))canvas.releasePointerCapture(e.pointerId);return true;
  }
  canvas.addEventListener('pointercancel',e=>{endDrag(e);press=null});
  canvas.addEventListener('pointerup',e=>{
    if(endDrag(e))return;
    if(!press||Math.hypot(e.clientX-press.x,e.clientY-press.y)>5||!state){press=null;return}press=null;select(hitId(e));
  });
  canvas.addEventListener('keydown',e=>{
    if(!state||!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','=','-'].includes(e.key))return;
    e.preventDefault();const side=camera.position.clone().sub(controls.target);
    if(['+','=','-'].includes(e.key)){
      side.multiplyScalar(e.key==='-'?1.15:1/1.15);side.clampLength(controls.minDistance,controls.maxDistance);
    }else{
      const lift=new THREE.Vector3(0,0,1);
      if(e.key==='ArrowLeft'||e.key==='ArrowRight')side.applyAxisAngle(lift,(e.key==='ArrowLeft'?-1:1)*.12);
      else{
        const polar=Math.acos(clamp(side.z/side.length(),-1,1));
        const angle=clamp(polar+(e.key==='ArrowUp'?-.1:.1),controls.minPolarAngle,controls.maxPolarAngle)-polar;
        side.applyAxisAngle(new THREE.Vector3().crossVectors(lift,side).normalize(),angle);
      }
    }
    camera.position.copy(controls.target).add(side);controls.update();dirtyTree=true;schedule();
  });
  $('treeToggle').onclick=()=>showTree(!treeOpen);$('closeTree').onclick=()=>showTree(false);$('search').oninput=renderTree;
  $('shell').onclick=()=>setStructure(!structure);$('reset').onclick=reset;
  $('joints').onclick=animateJoints;
  $('explode').onclick=()=>animateSpread(animation?1-animation.goal:spread>.005?0:1);
  $('spread').oninput=e=>{cancelAnimation();updateSpread(Number(e.target.value)/100)};
  $('move').onclick=()=>setMoving(!moving);$('hide').onclick=()=>{if(selection)toggleVisibility(selection)};$('clear').onclick=()=>select(null);
  for(const field of $('movement').querySelectorAll('input')){
    field.addEventListener('input',()=>{if(!selection||field.value===''||!Number.isFinite(field.valueAsNumber))return;const n=objects.get(selection);n.edit[field.name]=field.valueAsNumber;updateObjectPositions()});
  }
  $('undoMove').onclick=()=>{if(!selection)return;const n=objects.get(selection);n.edit.set(0,0,0);setMoving(true);updateObjectPositions();};
  document.addEventListener('keydown',e=>{if(e.key==='Escape'&&selection)select(null);});
  bindSelection(safeLoad);
  const query=matchMedia('(max-width:720px)');query.addEventListener('change',e=>{compactTree=e.matches;showTree(!compactTree)});
  showTree(treeOpen);resize();
  safeLoad();

}
