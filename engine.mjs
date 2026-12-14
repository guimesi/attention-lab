// Tiny two-layer Transformer decoder. Row-major arrays, no external runtime.
// The same forward pass is used in the browser and for training in Node.
export const D=16, H=2, K=D/H, F=24, MAX=8, C=6;
const vec=n=>new Float64Array(n);
export function init(vocab,random){
 const weights={};
 const matrix=(name,r,c,scale=Math.sqrt(6/(r+c)))=>{
  weights[name]=Array.from({length:r*c},()=>scale*(random()*2-1));
 };
 matrix('word',vocab.length,D,.42);
 matrix('pos',MAX,D,.11);
 for(let l=0;l<2;l++){
  for(const n of ['q','k','v','o'])matrix(n+l,D,D);
  matrix('in'+l,D,F);matrix('out'+l,F,D);
 }
 matrix('read',D,C); weights.bias=Array(C).fill(0);
 return {vocab,weights};
}
export function blank({weights}){
 return Object.fromEntries(Object.entries(weights).map(([name,m])=>[name,vec(m.length)]));
}
export function infer(model,words,{mute=-1,grad=null,label=0,temperature=1,causal=true,scale=true,shift=null}={}){
 const {weights:w,vocab}=model;
 const ids=words.map(word=>vocab.indexOf(word)),n=ids.length;
 if(n!==MAX||ids.some(i=>i<0))throw new Error('Sentence outside the model vocabulary or length limit');
 const tape=[],layers=[],track=!!grad;
 const variable=data=>({data,g:track?vec(data.length):null});
 function project(x,name,from=D,to=D){
  const a=w[name],y=variable(vec(n*to));
  for(let r=0;r<n;r++)for(let i=0;i<from;i++){
   const xi=x.data[r*from+i];
   for(let j=0;j<to;j++)y.data[r*to+j]+=xi*a[i*to+j];
  }
  if(track)tape.push(()=>{
   const dw=grad?.[name];
   for(let r=0;r<n;r++)for(let i=0;i<from;i++){
    const xi=x.data[r*from+i];
    let dx=0;
    for(let j=0;j<to;j++){
     const dy=y.g[r*to+j];
     dx+=a[i*to+j]*dy;
     if(dw)dw[i*to+j]+=xi*dy;
    }
    x.g[r*from+i]+=dx;
   }
  });
  return y;
 }
 function add(x,b){
  const y=variable(vec(x.data.length));
  for(let i=0;i<y.data.length;i++)y.data[i]=x.data[i]+b.data[i];
  if(track)tape.push(()=>{for(let i=0;i<y.g.length;i++){x.g[i]+=y.g[i];b.g[i]+=y.g[i]}});
  return y;
 }
 function norm(x){
  const y=variable(vec(n*D)),inv=vec(n);
  for(let r=0;r<n;r++){
   const base=r*D;let m=0,s=0;
   for(let i=base;i<base+D;i++)m+=x.data[i]/D;
   for(let i=base;i<base+D;i++)s+=(x.data[i]-m)**2/D;
   inv[r]=1/Math.sqrt(s+1e-5);
   for(let i=base;i<base+D;i++)y.data[i]=(x.data[i]-m)*inv[r];
  }
  if(track)tape.push(()=>{
   for(let r=0;r<n;r++){
    const base=r*D;let a=0,b=0;
    for(let i=base;i<base+D;i++){a+=y.g[i]/D;b+=y.g[i]*y.data[i]/D}
    for(let i=base;i<base+D;i++)x.g[i]+=(y.g[i]-a-y.data[i]*b)*inv[r];
   }
  });
  return y;
 }
 function relu(x){
  const y=variable(vec(x.data.length));
  for(let i=0;i<x.data.length;i++)y.data[i]=Math.max(0,x.data[i]);
  if(track)tape.push(()=>{for(let i=0;i<x.data.length;i++)if(x.data[i]>0)x.g[i]+=y.g[i]});
  return y;
 }
 function attend(x,l){
  const q=project(x,'q'+l),k=project(x,'k'+l),v=project(x,'v'+l);
  const z=variable(vec(n*D)),heads=[];
  const div=1/((scale?Math.sqrt(K):1)*temperature);
  for(let h=0;h<H;h++){
   const a=vec(n*n),scores=vec(n*n),enabled=l*H+h!==mute;
   heads.push({a,scores,enabled});
   for(let i=0;i<n;i++){
    const ii=i*D+h*K;let max=-Infinity,s=0;
    for(let j=0;j<n;j++){
     const jj=j*D+h*K;let dot=0;
     for(let d=0;d<K;d++)dot+=q.data[ii+d]*k.data[jj+d];
     const bias=shift&&shift.layer===l&&shift.head===h&&shift.row===i&&shift.col===j?shift.delta:0;
     scores[i*n+j]=causal&&j>i?-Infinity:dot*div+bias;
     max=Math.max(max,scores[i*n+j]);
    }
    for(let j=0;j<n;j++)s+=(a[i*n+j]=Math.exp(scores[i*n+j]-max));
    for(let j=0;j<n;j++){
     const p=(a[i*n+j]/=s),jj=j*D+h*K;
     if(enabled)for(let d=0;d<K;d++)z.data[ii+d]+=p*v.data[jj+d];
    }
   }
   if(track&&enabled)tape.push(()=>{
    const da=vec(n);
    for(let i=0;i<n;i++){
     const ii=i*D+h*K;let sum=0;
     for(let j=0;j<n;j++){
      const jj=j*D+h*K,p=a[i*n+j];let y=0;
      for(let d=0;d<K;d++){
       y+=z.g[ii+d]*v.data[jj+d];
       v.g[jj+d]+=p*z.g[ii+d];
      }
      da[j]=y;sum+=p*y;
     }
     for(let j=0;j<n;j++){
      const jj=j*D+h*K,ds=(da[j]-sum)*a[i*n+j]*div;
      for(let d=0;d<K;d++){
       q.g[ii+d]+=ds*k.data[jj+d];k.g[jj+d]+=ds*q.data[ii+d];
      }
     }
    }
   });
  }
  const out=project(z,'o'+l);
  layers.push({heads,q:q.data,k:k.data,v:v.data,norm:x.data,concat:z.data,out:out.data});
  return out;
 }
 const emb=variable(vec(n*D));
 for(let r=0;r<n;r++)for(let d=0;d<D;d++)emb.data[r*D+d]=w.word[ids[r]*D+d]+w.pos[r*D+d];
 let x=emb;
 for(let l=0;l<2;l++){
  const prev=x.data;
  x=add(x,attend(norm(x),l));
  const hidden=relu(project(norm(x),'in'+l,D,F)), ff=project(hidden,'out'+l,F,D);
  Object.assign(layers[l],{prev,residual:x.data,hidden:hidden.data,ff:ff.data});
  x=add(x,ff);layers[l].result=x.data;
 }
 x=norm(x);
 const logits=vec(C),p=vec(C),last=(n-1)*D;
 for(let j=0;j<C;j++){
  logits[j]=w.bias[j];
  for(let i=0;i<D;i++)logits[j]+=x.data[last+i]*w.read[i*C+j];
 }
 const max=Math.max(...logits);
 let sum=0;
 for(let j=0;j<C;j++)sum+=p[j]=Math.exp(logits[j]-max);
 for(let j=0;j<C;j++)p[j]/=sum;
 if(track){
  for(let j=0;j<C;j++){
   const dz=p[j]-((j===label?.98:0)+.02/C);
   grad.bias[j]+=dz;
   for(let i=0;i<D;i++){
    grad.read[i*C+j]+=dz*x.data[last+i];
    x.g[last+i]+=dz*w.read[i*C+j];
   }
  }
  for(let i=tape.length-1;i>=0;i--)tape[i]();
  for(let r=0;r<n;r++)for(let d=0;d<D;d++){
   grad.word[ids[r]*D+d]+=emb.g[r*D+d];
   grad.pos[r*D+d]+=emb.g[r*D+d];
  }
 }
 return {ids,p,logits,layers,emb:emb.data,final:x.data};
}
export const names=['Ana','Leo','Bia','Tom','Lia','Ian'],colors=['blue','green','pink','red','yellow','purple'];
export function phrase(a,b,c,d,q){
 return [names[a],'wears',colors[c],names[b],'wears',colors[d],names[q?b:a],'wears'];
}

