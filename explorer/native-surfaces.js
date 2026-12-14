import * as THREE from '../assets/articulation/vendor/three.module.js';

// 从冻结场景的物体材质加载独立贴图，保留源 UV。物体与邻件没有共享的再次烘焙图集，
// 遮挡、移动或放大都不会改变采样来源。切换房间时中止其余下载并关闭已解码图像。
export async function loadNativeSurfaces(root,version,signal){
  const get=async path=>{const r=await fetch(root+path+version,{signal});if(!r.ok)throw Error(path+': '+r.status);return r;};
  const doc=await (await get('native.json')).json();
  const names=Object.keys(doc.maps),images=new Map();let next=0;
  async function decode(){
    while(next<names.length){
      const name=names[next++],blob=await (await get('maps/'+name+'.webp')).blob();
      const im=await createImageBitmap(blob,{imageOrientation:'flipY',premultiplyAlpha:'none',colorSpaceConversion:'none'});
      images.set(name,im);
    }
  }
  const close=()=>{for(const image of images.values())image.close();images.clear();};
  async function geometry(){
    let b=await (await get(doc.geometry)).arrayBuffer();const p=new Uint8Array(b,0,2);
    if(p[0]===31&&p[1]===139)b=await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    if(b.byteLength!==doc.decoded)throw Error('Incomplete native geometry');return b;
  }
  const results=await Promise.allSettled([geometry(),...Array.from({length:Math.min(6,names.length)},decode)]);
  const rejected=results.find(r=>r.status==='rejected');
  if(rejected){close();throw rejected.reason;}
  return {doc,images,buf:results[0].value,close};
}

// 用同机位 Cycles 和实时渲染的表面颜色比值校准房间内的低频明暗及偏色。
// 体素为 Blender 世界 Z-up 米制包围盒内的 RGB 对数增益，按 X 最快的顺序存放。
// 材质仍实时受光。物体移动时按新位置采样，移出房间后逐渐恢复基础着色。
function createViewCalibration(data){
  const bytes=Uint8Array.from(atob(data.rgba),c=>c.charCodeAt(0));
  const [nx,ny,nz]=data.size;
  if(bytes.length!==4*nx*ny*nz)throw Error('Invalid room lighting calibration');
  const texture=new THREE.Data3DTexture(bytes,nx,ny,nz);
  texture.format=THREE.RGBAFormat;
  texture.minFilter=texture.magFilter=THREE.LinearFilter;
  texture.needsUpdate=true;
  const low=new THREE.Vector3(...data.min),extent=new THREE.Vector3(...data.max).sub(low);
  function apply(shader){
    shader.uniforms.roomGain={value:texture};
    shader.uniforms.roomMin={value:low};
    shader.uniforms.roomExtent={value:extent};
    shader.vertexShader='uniform vec3 roomMin, roomExtent; varying vec3 roomUV;\n'+shader.vertexShader.replace(
      '#include <worldpos_vertex>',
      '#include <worldpos_vertex>\nroomUV=((modelMatrix*vec4(transformed,1.)).xyz-roomMin)/roomExtent;'
    );
    shader.fragmentShader='uniform highp sampler3D roomGain; varying vec3 roomUV;\n'+shader.fragmentShader.replace(
      '#include <colorspace_fragment>',
      `vec3 uv=clamp(roomUV,0.,1.);
       float influence=1.-smoothstep(0.,0.16,distance(roomUV,uv));
       vec3 gain=(texture(roomGain,uv).rgb*255.-128.)/64.;
       gl_FragColor.rgb*=exp2(influence*gain);
       #include <colorspace_fragment>`
    );
  }
  return {apply,texture};
}

// 归档中的 base color 是线性常数或 sRGB 图。粗糙度、金属度、切线空间法线保持线性。
// 与原生网格相同的材质槽同时供普通与选中绘制；高亮只改变发光项，保留纹理与 UV。
export function createSurfaceLibrary(native,renderer,viewCalibration){
  const calibration=createViewCalibration(viewCalibration);
  const textures=new Map(),anisotropy=Math.min(8,renderer.capabilities.getMaxAnisotropy());
  for(const [id,image] of native.images){
    const texture=new THREE.Texture(image);texture.flipY=false;texture.anisotropy=anisotropy;
    texture.colorSpace=native.doc.maps[id]==='sRGB'?THREE.SRGBColorSpace:THREE.NoColorSpace;
    texture.wrapS=texture.wrapT=THREE.RepeatWrapping;texture.needsUpdate=true;textures.set(id,texture);
  }
  const selected=[],materials=native.doc.materials.map(info=>{
    const options={name:info.name,color:new THREE.Color(...info.base),roughness:info.roughness,metalness:info.metalness,side:THREE.DoubleSide,
      transparent:info.alpha<.99,opacity:info.alpha,depthWrite:info.alpha>=.99};
    // 网布等镂空纹理用 Alpha 裁切保留孔隙；透明部分不写入深度。
    if(info.alphaTest!=null)options.alphaTest=info.alphaTest;
    if(info.registeredPhoto){
      options.side=THREE.FrontSide;options.alphaTest=.5;
    }
    if(info.emissive)options.emissive=new THREE.Color(...info.emissive);
    for(const key of ['map','roughnessMap','metalnessMap','normalMap','bumpMap'])if(info[key])options[key]=textures.get(info[key]);
    if(info.bumpMap)options.bumpScale=info.bumpScale;
    if(info.normalMap)options.normalScale=new THREE.Vector2(info.normalScale,info.normalScale);
    if(info.specularIntensity!=null)options.specularIntensity=info.specularIntensity;
    if(info.sheen>0){
      options.sheen=info.sheen;options.sheenColor=new THREE.Color(...info.sheenColor);options.sheenRoughness=info.sheenRoughness;
    }
    const mat=info.transmission>0||info.specularIntensity!=null||info.sheen>0
      ?new THREE.MeshPhysicalMaterial({...options,transmission:info.transmission||0,ior:info.ior??1.5,thickness:.012})
      :new THREE.MeshStandardMaterial(options);
    const highlight=mat.clone();
    // 颜色直接接入 Blender 的 Height 插口时按线性亮度取值；复用已解码的同一张彩图，
    // 让网孔、织线高度和原始 UV 对齐，单位强度来自源节点的 Distance × Strength。
    mat.onBeforeCompile=highlight.onBeforeCompile=info.bumpFromColor?shader=>{
      calibration.apply(shader);
      const chunk=THREE.ShaderChunk.bumpmap_pars_fragment.replace(/texture2D\( bumpMap, ([^)]+) \)\.x/g,
        'dot( texture2D( bumpMap, $1 ).rgb, vec3(0.2126,0.7152,0.0722) )');
      shader.fragmentShader=shader.fragmentShader.replace('#include <bumpmap_pars_fragment>',chunk);
    }:calibration.apply;
    // 透明画布没有窗外背景。仅对有 Blender 环境透射测量的玻璃补足该部分；
    // 窗后有真实几何时覆盖率为一，原有折射和反射仍由物理材质计算。
    const exteriorGain=viewCalibration.transmittedEnvironment?.[info.name];
    if(exteriorGain&&info.transmission>0){
      mat.onBeforeCompile=highlight.onBeforeCompile=shader=>{
        calibration.apply(shader);
        shader.uniforms.exteriorGain={value:new THREE.Vector3(...exteriorGain)};
        shader.fragmentShader='uniform vec3 exteriorGain;\n'+shader.fragmentShader.replace(
          '#include <colorspace_fragment>',
          `float missingBackground=1.0-clamp(gl_FragColor.a,0.0,1.0);
           gl_FragColor.rgb*=exp2(missingBackground*exteriorGain);
           gl_FragColor.a=1.0;
           #include <colorspace_fragment>`
        );
      };
    }
    highlight.emissive.add(new THREE.Color(.06,.20,.10));selected.push(highlight);return mat;
  });
  const dispose=()=>{calibration.texture.dispose();for(const m of [...materials,...selected])m.dispose();for(const t of textures.values())t.dispose();native.close();};
  return {materials,selected,dispose};
}

// 按原生顶点位置、分裂法线与面角 UV 建立网格，原材质边界和 UV 接缝保持独立。
// 每个对象仍对应同一个场景图节点，射线拾取与父子操作不受材质分组影响。
export function createNativeMesh(info,native,library,kind){
  const buf=native.buf,g=new THREE.BufferGeometry();
  const p=info.position,n=info.normal,u=info.uv,ix=info.index;
  g.setAttribute('position',new THREE.BufferAttribute(new Float32Array(buf,p.offset,p.count),3));
  g.setAttribute('normal',new THREE.BufferAttribute(new Int8Array(buf,n.offset,n.count),3,true));
  g.setAttribute('uv',new THREE.Float16BufferAttribute(new Uint16Array(buf,u.offset,u.count),2));
  const index=info.index32?new Uint32Array(buf,ix.offset,ix.count):new Uint16Array(buf,ix.offset,ix.count);
  g.setIndex(new THREE.BufferAttribute(index,1));
  const normal=[],selected=[];
  for(const [start,count,mat] of info.groups){g.addGroup(start,count,normal.length);normal.push(library.materials[mat]);selected.push(library.selected[mat]);}
  g.computeBoundingBox();g.computeBoundingSphere();
  const mesh=new THREE.Mesh(g,normal);mesh.userData.id=info.id;mesh.userData.normal=normal;mesh.userData.selected=selected;
  mesh.castShadow=kind!=='floor';mesh.receiveShadow=true;return mesh;
}


// 按重建回执的平面中心、正交轴和米制尺寸恢复正面的照片层。贴图的透明区露出原板面，
// 框沿继续使用原生网格。顶点沿用 Blender 世界坐标，返回的网格挂在原物体组下以继承交互。
export function createPhotoSurface(id,surface,library){
  const u=new THREE.Vector3(...surface.u_axis),v=new THREE.Vector3(...surface.v_axis);
  const normal=new THREE.Vector3().crossVectors(u,v).normalize();
  const center=new THREE.Vector3(...surface.center).addScaledVector(normal,surface.normal_offset_m);
  const [width,height]=surface.size_m,geometry=new THREE.PlaneGeometry(width,height);
  geometry.applyMatrix4(new THREE.Matrix4().makeBasis(u,v,normal).setPosition(center));
  const material=library.materials[surface.material],mesh=new THREE.Mesh(geometry,material);
  mesh.userData={id,normal:material,selected:library.selected[surface.material]};
  mesh.receiveShadow=true;
  return mesh;
}
