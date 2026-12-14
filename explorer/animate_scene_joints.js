import * as THREE from '../assets/articulation/vendor/three.module.js';

// 输入是冻结姿态下的原生三角索引和已核验的部件区间。只拆分跨固定/可动部件的物体，
// 同一部件仍共享原始 UV、法线和材质。单独计算各部件包围盒，供拾取和高亮框使用。
export function bindJointParts(mesh,binding){
  if(!Array.isArray(binding)){
    mesh.userData.joint=binding;
    return [mesh];
  }
  const source=mesh.geometry,sections=new Map(),index=source.index.array;
  function append(joint,start,end,material){
    if(end===start)return;
    if(!sections.has(joint))sections.set(joint,[]);
    sections.get(joint).push({start,end,material});
  }
  let span=0;
  for(const group of source.groups){
    let cursor=group.start;
    const end=cursor+group.count;
    while(span<binding.length && binding[span][0]<end){
      const [start,count,joint]=binding[span++];
      if(start<cursor||start+count>end||count<=0||count%3)throw Error('Invalid joint binding for '+mesh.userData.id);
      append(null,cursor,start,group.materialIndex);
      append(joint,start,start+count,group.materialIndex);
      cursor=start+count;
    }
    append(null,cursor,end,group.materialIndex);
  }
  if(span!==binding.length)throw Error('Joint binding exceeds native mesh');
  const parts=[],point=new THREE.Vector3(),position=source.attributes.position;
  for(const [joint,ranges] of sections){
    const geometry=new THREE.BufferGeometry(),bounds=new THREE.Box3();
    for(const [name,attribute] of Object.entries(source.attributes))geometry.setAttribute(name,attribute);
    const indices=new index.constructor(ranges.reduce((n,r)=>n+r.end-r.start,0));
    let offset=0;
    for(const {start,end,material} of ranges){
      indices.set(index.subarray(start,end),offset);
      const last=geometry.groups.at(-1);
      if(last?.materialIndex===material)last.count+=end-start;
      else geometry.addGroup(offset,end-start,material);
      offset+=end-start;
    }
    for(const vertex of indices)bounds.expandByPoint(point.fromBufferAttribute(position,vertex));
    geometry.setIndex(new THREE.BufferAttribute(indices,1));
    geometry.boundingBox=bounds;
    geometry.boundingSphere=bounds.getBoundingSphere(new THREE.Sphere());
    const part=new THREE.Mesh(geometry,mesh.material);
    part.userData={...mesh.userData,joint};
    part.castShadow=mesh.castShadow;part.receiveShadow=mesh.receiveShadow;
    parts.push(part);
  }
  source.dispose();
  return parts;
}

// 关节在源模型的局部坐标中插值，再变换到网页网格使用的世界坐标；每个部件只应用一次。
// 桌面和它支撑的独立场景节点可绑定同一控制器。物体编辑、显隐和爆炸偏移仍由外层组管理。
export function createJointPose(definitions,meshes){
  const joints=new Map();
  for(const [id,data] of Object.entries(definitions)){
    const basis=new THREE.Matrix4().fromArray(data.basis);
    joints.set(id,{basis,inverse:basis.clone().invert(),axis:new THREE.Vector3(...data.axis).normalize(),
      type:data.type,travel:data.travel,matrix:new THREE.Matrix4(),parts:[]});
  }
  for(const mesh of meshes){
    if(!mesh.userData.joint)continue;
    const joint=joints.get(mesh.userData.joint);
    if(!joint)throw Error('Missing joint '+mesh.userData.joint);
    mesh.matrixAutoUpdate=false;joint.parts.push(mesh);
  }
  const local=new THREE.Matrix4(),offset=new THREE.Vector3();
  return progress=>{
    for(const joint of joints.values()){
      if(progress===0)joint.matrix.identity();
      else{
        const amount=joint.travel*progress;
        if(joint.type==='prismatic')local.makeTranslation(offset.copy(joint.axis).multiplyScalar(amount));
        else local.makeRotationAxis(joint.axis,amount);
        joint.matrix.copy(joint.basis).multiply(local).multiply(joint.inverse);
      }
      for(const part of joint.parts){part.matrix.copy(joint.matrix);part.matrixWorldNeedsUpdate=true;}
    }
  };
}
