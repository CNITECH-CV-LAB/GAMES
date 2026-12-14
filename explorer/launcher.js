(() => {
  const qs = key => document.getElementById(key);
  const rooms = {
    '67d702f2e8': {name:'Research office',dataset:'ScanNet++',home:18},
    'room_0': {name:'Living room',dataset:'Replica',home:19},
    'b20a261fdf': {name:'Shared workspace',dataset:'ScanNet++',home:16},
    '39f36da05b': {name:'Computer office',dataset:'ScanNet++',home:0}
  };
  const icons = {
    tree:'<path d="M5 3v14a2 2 0 0 0 2 2h4M5 8h6"/><rect x="13" y="5" width="7" height="6" rx="1"/><rect x="13" y="16" width="7" height="6" rx="1"/>',
    shell:'<path d="m3 8 9-5 9 5v10l-9 4-9-4zM3 8l9 5 9-5M12 13v9"/>',
    reset:'<path d="M4 11a8 8 0 1 1 2 6M4 4v7h7"/>',
    expand:'<path d="M3 9V3h6m6 0h6v6m0 6v6h-6M9 21H3v-6"/>',
    close:'<path d="m5 5 14 14M19 5 5 19"/>',
    move:'<path d="M12 2v20M2 12h20M8 6l4-4 4 4m-8 12 4 4 4-4M6 8l-4 4 4 4m12-8 4 4-4 4"/>',
    eye:'<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="2.7"/>',
    off:'<path d="m3 3 18 18M10 5a11 11 0 0 1 2 0c6 0 10 7 10 7a20 20 0 0 1-3 4M6 7a24 24 0 0 0-4 5s4 7 10 7c1.5 0 3-.5 4-1"/>',
    down:'<path d="m6 9 6 6 6-6"/>',right:'<path d="m9 6 6 6-6 6"/>',
    joints:'<circle cx="7" cy="17" r="2.5"/><circle cx="15" cy="7" r="2.5"/><path d="m8.5 15 5-6M3 21h9m5-15 4 2"/>',
    explode:'<path d="m12 9 4 2v4l-4 2-4-2v-4zM3 7l4-4m-4 0h4v4m14 10-4 4m4 0h-4v-4"/>'
  };
  function icon(key){return '<svg aria-hidden="true" viewBox="0 0 24 24">'+icons[key]+'</svg>'}
  document.querySelectorAll('[data-icon]').forEach(e=>e.innerHTML=icon(e.dataset.icon));
  const localFrame=location.protocol==='file:' && window.parent!==window;
  const embedded=localFrame || window.frameElement?.id==='explorer-frame';
  const getRoom=()=>{
    const id=embedded && !localFrame?window.frameElement.dataset.scene:location.hash.slice(1);
    return Object.hasOwn(rooms,id)?id:Object.keys(rooms)[0];
  };
  if(embedded){
    const label=document.createElement('strong');label.id='embedded-name';qs('scene').after(label);qs('scene').hidden=true;
  }
  const full=qs('full');
  full.onclick=async()=>{
    try{
      if(document.fullscreenElement) await document.exitFullscreen();
      else if(document.documentElement.requestFullscreen) await document.documentElement.requestFullscreen();
      else window.open(location.href,'_blank','noopener');
    }catch{window.open(location.href,'_blank','noopener');}
  };
  document.addEventListener('fullscreenchange',()=>{const n=document.fullscreenElement?'Exit fullscreen':'Fullscreen';full.title=n;full.setAttribute('aria-label',n)});
  const orbitFrame=(id,angle)=>'../assets/scenes/'+id+'/'+String(angle).padStart(2,'0')+'.webp'+((id==='room_0'||id==='67d702f2e8')?'?v=final-cycles1':'');
  function setTitle(id){if(embedded)qs('embedded-name').textContent=rooms[id].name;qs('dataset').textContent=rooms[id].dataset;qs('scene').value=id;}
  function fallback(message) {
    [qs('sidebar'),qs('hint'),qs('selected'),qs('bottom'),qs('treeToggle'),qs('reset'),qs('shell'),qs('loading'),qs('canvas-host')].forEach(n=>n.hidden=true);
    qs('orbit-fallback').hidden=false;qs('fallbackReason').textContent=message;
    let request=0;
    function frame(){
      const id=getRoom(),token=++request,url=orbitFrame(id,qs('fallbackAngle').value),next=new Image();
      next.onload=()=>{if(token===request){qs('fallbackPicture').src=url;qs('fallbackPicture').hidden=false;}};
      next.src=url;
    }
    function refresh(){qs('fallbackPicture').hidden=true;const id=getRoom();setTitle(id);qs('fallbackAngle').value=rooms[id].home;frame();}
    bindSelection(refresh);qs('fallbackAngle').oninput=frame;refresh();
  }
  // 独立页保留浏览器前进/后退。嵌入页从外层按钮直接接收最终意图，避免过期消息又选回上一间。
  function bindSelection(refresh){
    qs('scene').onchange=()=>{history.pushState(null,'','#'+qs('scene').value);refresh();};
    if(embedded && !localFrame)document.addEventListener('games:select-scene',refresh);
    else window.addEventListener('hashchange',refresh);
  }
  setTitle(getRoom());
  function loadViewer() {
    if (location.protocol !== 'file:') return import('./viewer.js?v=individuals2');
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = './local/viewer-runtime.js';
      script.onload = () => resolve(script.viewerModule);
      script.onerror = () => reject(new Error('Could not open the local 3D viewer.'));
      document.head.append(script);
    });
  }
  loadViewer().then(m=>m.startExplorer({rooms,icon,getRoom,setTitle,bindSelection})).catch(error=>{
    console.warn('Scene explorer is using its turntable preview.',error);
    fallback('The 3D viewer could not load. Drag the slider to rotate the rendered scene.');
  });
})();
