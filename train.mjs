import fs from 'node:fs';
import {init,blank,infer,names,colors,phrase} from './engine.mjs';
const seed=Number(process.argv[2]||42), updates=Number(process.argv[3]||2200);
let state=seed;
function rnd(){state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296}
const six=()=>Math.floor(6*rnd());
const vocab=[...names,'wears',...colors];
const examples=[];
for(let a=0;a<6;a++)for(let b=0;b<6;b++)for(let c=0;c<6;c++)for(let d=0;d<6;d++)for(let q=0;q<2;q++){
 if(a!==b&&c!==d)examples.push({words:phrase(a,b,c,d,q),y:q?d:c,held:(a*13+b*7+c*3+d)%9===0});
}
const data=examples.filter(e=>!e.held);
const model=init(vocab,rnd),mom=blank(model),vel=blank(model),batch=24;
const keys=Object.keys(mom);
for(let t=1;t<=updates;t++){
 const grad=blank(model);
 const lr=.005*Math.min(t/65,1)*(.12+.88*Math.cos(t/updates*Math.PI/2)**2);
 let loss=0;
 for(let i=0;i<batch;i++){
  const {words,y}=data[Math.floor(rnd()*data.length)];
  const {p}=infer(model,words,{grad,label:y});
  loss-=Math.log(Math.max(1e-9,p[y]))/batch;
 }
 let norm=0;
 for(const k of keys)for(const g of grad[k])norm+=(g/batch)**2;
 const factor=1/(batch*Math.max(1,Math.sqrt(norm)));
 const c1=1/(1-Math.pow(.9,t)),c2=1/(1-Math.pow(.999,t));
 for(const k of keys){
  const w=model.weights[k],m=mom[k],v=vel[k];
  for(let i=0;i<w.length;i++){
   const g=grad[k][i]*factor;
   m[i]=.9*m[i]+.1*g;v[i]=.999*v[i]+.001*g*g;
   w[i]-=lr*(c1*m[i]/(Math.sqrt(c2*v[i])+1e-8)+.005*w[i]);
  }
 }
 if(t%300===0)console.log('step',t,'minibatch NLL',loss.toFixed(3));
}
for(const k of keys)model.weights[k]=model.weights[k].map(v=>+v.toFixed(7));
const held=examples.filter(e=>e.held);
const wrong=examples.filter(e=>{const {p}=infer(model,e.words);return p[e.y]!==Math.max(...p)});
model.stats={seed,updates,batch,parameters:Object.values(model.weights).reduce((s,m)=>s+m.length,0),examples:examples.length,held:held.length,errors:wrong.length,testErrors:wrong.filter(e=>e.held).length};
console.log(model.stats,wrong[0]);
for(const q of [0,1]){
 const run=infer(model,phrase(0,1,0,1,q));
 console.log('prediction',Array.from(run.p,v=>v.toFixed(3)).join(' '));
 for(const l of run.layers)for(const h of l.heads)console.log(Array.from(h.a.slice(-8),v=>v.toFixed(2)).join(' '));
}
fs.writeFileSync(process.argv[4]||'weights.json',JSON.stringify(model));

