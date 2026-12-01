'use strict';
// MuJoCo compiled vertices already include mesh centering/scaling. The matching
// geom_xpos / geom_xmat transforms are exported by the same model, in Z-up space.
const robotViewer={request:0,renderer:null,meshes:[],version:null,robot:null,mode:null,skeleton:null,width:0,height:0,
 disposeScene(scene,light,extraGeometries){
  const geometries=new Set(extraGeometries||[]),materials=new Set();
  if(scene)scene.traverse(object=>{
   if(object.geometry)geometries.add(object.geometry);
   if(Array.isArray(object.material))object.material.forEach(m=>materials.add(m));
   else if(object.material)materials.add(object.material);
  });
  geometries.forEach(item=>item.dispose?.());materials.forEach(item=>item.dispose?.());light?.shadow?.map?.dispose?.();
 },
 ensureRenderer(){
  if(!this.renderer){
   const renderer=new THREE.WebGLRenderer({canvas:$('retarget-canvas'),antialias:true,alpha:false});
   renderer.setPixelRatio(Math.min(devicePixelRatio||1,2));renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
   renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1;
   this.renderer=renderer;
  }
 },
 createStage(){
  const scene=new THREE.Scene();scene.background=new THREE.Color('#fafafa');scene.fog=new THREE.Fog('#fafafa',12,40);
  const camera=new THREE.PerspectiveCamera(38,1,.03,100);camera.up.set(0,0,1);
  const ambient=new THREE.HemisphereLight(0xffffff,0xdfe4e8,1.1);ambient.position.set(0,0,1);scene.add(ambient);
  const light=new THREE.DirectionalLight(0xffffff,2);light.castShadow=true;light.shadow.mapSize.set(1024,1024);
  light.shadow.camera.left=-2.5;light.shadow.camera.right=2.5;light.shadow.camera.top=2.5;light.shadow.camera.bottom=-2.5;
  light.shadow.camera.near=.1;light.shadow.camera.far=12;light.shadow.bias=-.0002;light.shadow.normalBias=.01;light.shadow.radius=3;
  scene.add(light,light.target);
  const fill=new THREE.DirectionalLight(0xddeaff,.7);fill.position.set(-3,-4,5);scene.add(fill);
  const floor=new THREE.Mesh(new THREE.PlaneGeometry(200,200),new THREE.MeshStandardMaterial({color:0xffffff,roughness:1,metalness:0}));
  floor.position.z=-.005;floor.receiveShadow=true;scene.add(floor);
  return {scene,camera,light};
 },
 async fetchMeshData(query){
  const session=typeof state!=='undefined'?state.session:null;
  const response=await fetch('/api/retarget/mesh-data'+query,{credentials:'same-origin',headers:{'X-MotionFarm-Request':'1'}});
  if(typeof state!=='undefined'&&session!==state.session)throw new DOMException('会话已切换','AbortError');
  if(!response.ok){
   const body=await response.json().catch(()=>null);
   if(response.status===401&&typeof showLogin==='function')showLogin();
   if(body?.must_change&&typeof showPassword==='function')showPassword(true);
   const error=new Error(body?.error||'实体模型加载失败，请刷新后重试');
   error.status=response.status;throw error;
  }
  const binary=await response.arrayBuffer();
  if(typeof state!=='undefined'&&session!==state.session)throw new DOMException('会话已切换','AbortError');
  return binary;
 },
 async load(clip){
  const request=++this.request;
  if(Array.isArray(clip?.joints)&&!clip.poses){
   if(!clip.joints.length||!Array.isArray(clip.parents))throw new Error('骨架预览数据不完整');
   await this.initializeSkeleton(clip,request);
   return request===this.request;
  }
  const robot=clip.metadata?.robot||'unitree_g1_23dof';
  if(this.mode!=='mesh'||robot!==this.robot||clip.version!==this.version)await this.initialize(robot,request);
  if(request!==this.request)return false;
  if(clip.version!==this.version||clip.poses[0]?.length!==this.meshes.length)throw new Error('机器人模型与动作版本不匹配');
  return true;
 },
 async initialize(robot,request){
  const query='?robot='+encodeURIComponent(robot);
  const manifest=await api('/api/retarget/model'+query);
  if(request!==this.request)return;
  const binary=await this.fetchMeshData(query);
  if(request!==this.request)return;
  let scene=null,camera=null,light=null,meshes=[];
  const builtGeometries=[];
  try{
   ({scene,camera,light}=this.createStage());
   const geometries={};
   for(const [key,info] of Object.entries(manifest.meshes)){
    const geometry=new THREE.BufferGeometry();builtGeometries.push(geometry);
    geometry.setAttribute('position',new THREE.BufferAttribute(new Float32Array(binary,info.vertex_offset,info.vertices*3),3));
    geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(binary,info.index_offset,info.indices),1));geometry.computeVertexNormals();geometry.computeBoundingSphere();geometries[key]=geometry;
   }
   meshes=manifest.geoms.map(info=>{
    // Match desktop: every robot uses a dark gray preview material.
    const color=new THREE.Color(0x454b52);
    const geometry=info.mesh===null?new THREE.BoxGeometry(...info.size.map(x=>x*2)):geometries[info.mesh];
    if(!geometry)throw new Error('机器人模型几何缺失');
    const mesh=new THREE.Mesh(geometry,new THREE.MeshStandardMaterial({color,metalness:.08,roughness:.7}));
    mesh.name=info.body;mesh.castShadow=true;mesh.receiveShadow=true;scene.add(mesh);return mesh;
   });
   this.ensureRenderer();
  }catch(error){
   this.disposeScene(scene,light,builtGeometries);
   throw error;
  }
  if(request!==this.request){this.disposeScene(scene,light,builtGeometries);return;}
  const oldScene=this.scene,oldLight=this.light;
  Object.assign(this,{scene,camera,light,meshes,mode:'mesh',skeleton:null,version:manifest.version,robot,width:0,height:0});
  this.disposeScene(oldScene,oldLight);
 },
 async initializeSkeleton(clip,request){
  let scene=null,camera=null,light=null,skeleton=null;
  try{
   ({scene,camera,light}=this.createStage());
   const bones=[];
   for(let i=0;i<clip.parents.length;i++){const parent=clip.parents[i];if(parent>=0&&parent<clip.parents.length)bones.push([parent,i]);}
   const positions=new Float32Array(Math.max(1,bones.length)*6);
   const attr=new THREE.BufferAttribute(positions,3);
   const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',attr);
   const lines=new THREE.LineSegments(geometry,new THREE.LineBasicMaterial({color:0x286879}));
   scene.add(lines);
   skeleton={bones,positions,attr};
   this.ensureRenderer();
  }catch(error){
   this.disposeScene(scene,light);
   throw error;
  }
  if(request!==this.request){this.disposeScene(scene,light);return;}
  const oldScene=this.scene,oldLight=this.light;
  Object.assign(this,{scene,camera,light,meshes:[],mode:'skeleton',skeleton,version:null,robot:clip.metadata?.robot||'custom',width:0,height:0});
  this.disposeScene(oldScene,oldLight);
 },
 render(clip,index,s){
  if(!this.renderer||!this.scene||!this.camera)return;
  const canvas=$('retarget-canvas'),width=canvas.clientWidth,height=canvas.clientHeight;if(!width||!height)return;
  if(width!==this.width||height!==this.height){
   this.width=width;this.height=height;
   this.renderer.setSize(width,height,false);this.camera.aspect=width/height;this.camera.updateProjectionMatrix();
  }
  let x=0,y=0,z=.8;
  if(this.mode==='skeleton'&&this.skeleton&&Array.isArray(clip.joints)){
   const pts=clip.joints[index];if(!pts?.length)return;
   const {bones,positions,attr}=this.skeleton;
   for(let i=0;i<bones.length;i++){
    const a=pts[bones[i][0]],b=pts[bones[i][1]];if(!a||!b)continue;
    const o=i*6;positions[o]=a[0];positions[o+1]=-a[2];positions[o+2]=a[1];positions[o+3]=b[0];positions[o+4]=-b[2];positions[o+5]=b[1];
   }
   attr.needsUpdate=true;
   x=pts[0][0];y=-pts[0][2];z=Math.max(.4,pts[0][1]);
  }else{
   const poses=clip.poses?.[index];if(!poses)return;
   for(let i=0;i<this.meshes.length;i++){
    const p=poses[i];this.meshes[i].position.set(p[0],p[1],p[2]);this.meshes[i].quaternion.set(p[3],p[4],p[5],p[6]);
   }
   const root=clip.roots[index];x=root[0];y=root[1];
  }
  // Follow translation, keeping the full robot large enough to inspect.
  const distance=Math.max(1.5,3.2/s.zoom);
  this.camera.position.set(x+Math.cos(s.yaw)*Math.cos(s.pitch)*distance,y+Math.sin(s.yaw)*Math.cos(s.pitch)*distance,z+Math.sin(s.pitch)*distance);
  this.camera.lookAt(x,y,z);this.light.position.set(x+3,y-2,6);this.light.target.position.set(x,y,.6);
  this.renderer.render(this.scene,this.camera);
 },
 clear(){this.request++;if(this.renderer){this.renderer.clear();}}
};
