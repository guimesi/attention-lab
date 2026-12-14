import fs from 'node:fs';
import assert from 'node:assert/strict';
import {infer,phrase,D,K} from './engine.mjs';
const m=JSON.parse(fs.readFileSync(new URL('weights.json',import.meta.url)));
let n=0,errors=0;
for(let a=0;a<6;a++)for(let b=0;b<6;b++)for(let c=0;c<6;c++)for(let d=0;d<6;d++)for(let q=0;q<2;q++){
 if(a===b||c===d)continue;
 const run=infer(m,phrase(a,b,c,d,q));n++;
 if(run.p[q?d:c]!==Math.max(...run.p))errors++;
 for(const l of run.layers)for(const h of l.heads)for(let i=0;i<8;i++){
  const row=h.a.slice(i*8,i*8+8);
  assert.ok(row.slice(i+1).every(x=>x===0));assert.ok(Math.abs(row.reduce((x,y)=>x+y)-1)<1e-9);
 }
}
assert.equal(n,1800);assert.equal(errors,0);
const words=phrase(0,1,0,1,0);
for(const causal of [true,false])for(const scale of [true,false])for(const temperature of [.3,1,3]){
 const a=infer(m,words,{causal,scale,temperature,shift:{layer:0,head:0,row:7,col:2,delta:-3}});
 assert.ok(a.p.every(Number.isFinite));assert.ok(Math.abs(a.p.reduce((x,y)=>x+y)-1)<1e-9);
 for(const l of a.layers)for(let head=0;head<2;head++)for(let r=0;r<8;r++)for(let k=0;k<K;k++){
  const j=head*K+k;
  let mix=0;
  for(let c=0;c<8;c++)mix+=l.heads[head].a[r*8+c]*l.v[c*D+j];
  assert.ok(Math.abs(mix-l.concat[r*D+j])<1e-10);
  assert.ok(Math.abs(l.prev[r*D+j]+l.out[r*D+j]+l.ff[r*D+j]-l.result[r*D+j])<1e-10);
 }
}
console.log({n,errors,checks:'OK'});