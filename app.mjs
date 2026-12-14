import {infer,phrase,names,colors,D,K} from './engine.mjs';
const $=id=>document.getElementById(id);
let en=new URL(location.href).searchParams.get('lang')==='en';
const t=(a,b)=>en?b:a;
const num=(x,d=2)=>Number(x.toFixed(d)).toLocaleString(en?'en-US':'pt-BR',{minimumFractionDigits:d,maximumFractionDigits:d});
const pct=(p,d=1)=>p>0&&p<.0005?t('&lt;0,1%','&lt;0.1%'):num(p*100,d)+'%';
const text=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const paths={code:'M7 6l-6 6 6 6M17 6l6 6-6 6M14 4l-4 16',reset:'M3 11a9 9 0 1 1 1.4 6M3 4v7h7',swap:'M4 7h16l-4-4M20 17H4l4 4',search:'M18 10a8 8 0 1 1-16 0 8 8 0 1 1 16 0M16 16l6 6',close:'M6 6l12 12M18 6 6 18',page:'M4 2h11l5 5v15H4zM14 2v6h6M8 12h8M8 16h6',check:'M4 12l5 5L20 6',book:'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',stack:'M2 6l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',eye:'M2 12Q12-4 22 12Q12 28 2 12M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0'};
const icon=k=>'<svg aria-hidden="true" viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[k]+'"/></svg>';
const options=(a,sel)=>a.map((x,i)=>'<option value="'+i+'" '+(sel===i?'selected':'')+'>'+x+'</option>').join('');
function header(tabs,current){
 document.documentElement.lang=en?'en':'pt-BR';
 $('home').href=t('https://guimesi.github.io/#lab','https://guimesi.github.io/en.html#lab');$('home').setAttribute('aria-label',t('Voltar ao portfólio','Back to portfolio'));
 const appName=location.pathname.split('/').filter(Boolean).at(-2);
 $('pt').setAttribute('aria-pressed',!en);$('en').setAttribute('aria-pressed',en);
 $('source').innerHTML=icon('code')+t('Código, dados e testes','Code, data and tests');
 $('menu').innerHTML=tabs.map(([key,name])=>'<a href="#'+key+'" '+(current===key?'aria-current="page"':'')+'>'+name+'</a>').join('')+'<a href="'+$('source').getAttribute('href')+'" download>'+icon('code')+t('Código','Code')+'</a>';
}
function boot(){
 for(const id of ['pt','en'])$(id).onclick=()=>{
  if(en===(id==='en'))return;
  en=id==='en';const u=new URL(location.href);u.searchParams.set('lang',id);history.replaceState(null,'',u);render(true)
 };
 addEventListener('hashchange',()=>{render();window.scrollTo(0,0)});
 $('loading').hidden=true;$('app').hidden=false;render();
}

const palette=['#235aff','#0c956b','#db3986','#dd4036','#c18510','#864adf'];
const labels=()=>t(['azul','verde','rosa','vermelho','amarelo','roxo'],colors);
const defaults=()=>({a:0,b:1,c:0,d:1,q:0,step:0,layer:0,head:0,r:7,j:2,i:0,temp:1,scale:true,causal:true,delta:0});
let s=defaults(),model,run,L,H,tokens,rows,top;
const fmtPred=(r)=>{const i=r.p.indexOf(Math.max(...r.p));return labels()[i]+' ('+pct(r.p[i])+')'};
function changeNote(){
 const prev=infer(model,phrase(s.a,s.b,s.c,s.d,s.q),{causal:s.causal,scale:s.scale,temperature:s.temp});
 const before=prev.layers[s.layer].heads[s.head].a[s.r*8+s.j],now=H.a[s.r*8+s.j];
 return '<div class="compare"><div><span>'+t('Sem ajuste','No adjustment')+'</span><b>'+fmtPred(prev)+'</b></div><div><span>'+t('Com ajuste','Adjusted')+'</span><b>'+fmtPred(run)+'</b></div><p>'+t('Atenção nesta célula de ','Attention in this cell went from ')+pct(before)+t(' para ',' to ')+pct(now)+'.</p>'+(s.delta===12&&s.j===3&&s.r===7&&s.layer===0&&s.head===0&&!s.q&&now>.5&&top!==s.c?'<p>'+t('O último “usa” agora dá mais peso a Leo, embora a frase peça a cor de Ana. Reduza o ajuste até voltar a acertar.','The last “wears” now gives more weight to Leo, though the question asks about Ana. Reduce the adjustment until the prediction recovers.')+'</p>':'')+'</div>';
}
const steps=()=>t(['Tokens','Q, K e V','Atenção','Mistura','Bloco','Previsão'],['Tokens','Q, K & V','Attention','Mixing','Block','Prediction']);
const pick=(key,label,choices,selected)=>'<label class="pick"><select data-key="'+key+'" aria-label="'+label+'">'+options(choices,selected)+'</select></label>';
const row=(x,i=s.r,n=D)=>Array.from(x.slice(i*n,i*n+n));
const seg=(x,i=s.r)=>row(x,i).slice(s.head*K,s.head*K+K);
const sum=a=>a.reduce((x,y)=>x+y,0);
const dot=(v,w)=>sum(v.map((x,i)=>x*w[i]));
const val=(x,d=3)=>num(x,d);
const formula=(...parts)=>'<div class="math">'+parts.map(a=>'<div>'+a+'</div>').join('')+'</div>';
const headerText=(a,b)=>'<h2>'+a+'</h2><p>'+b+'</p>';
const fmt=(x,d=2)=>x<0?'('+num(x,d)+')':num(x,d);
const tokenLabel=i=>tokens[i]+' · '+(i+1);
function evaluate(){
 run=infer(model,phrase(s.a,s.b,s.c,s.d,s.q),{causal:s.causal,scale:s.scale,temperature:s.temp,shift:{layer:s.layer,head:s.head,row:s.r,col:s.j,delta:s.delta}});
 tokens=[names[s.a],t('usa','wears'),labels()[s.c],names[s.b],t('usa','wears'),labels()[s.d],names[s.q?s.b:s.a],t('usa','wears')];
 rows=tokens.map((w,i)=>tokenLabel(i));
 top=run.p.indexOf(Math.max(...run.p)); L=run.layers[s.layer];H=L.heads[s.head];
}
function intro(){
 $('intro').innerHTML='<div><h1>'+t('Qual é a próxima palavra?','What’s the next word?')+'</h1><p>'+t('Troque o nome ou uma cor. Acompanhe a previsão de um Transformer em seis etapas.','Change the name or a color. Follow a Transformer’s prediction in six steps.')+'</p></div><button class="btn" data-act="reset">'+icon('reset')+t('Reiniciar','Reset')+'</button>';
 const wear=t(' usa ',' wears ');
 const colorSel=(key,l)=>'<span class="word" style="--tint:'+palette[s[key]]+'">'+pick(key,l,labels(),s[key])+'</span>';
 $('seq').innerHTML='<div class="line"><span>'+names[s.a]+wear+'</span>'+colorSel('c',t('Cor de ','Color for ')+names[s.a])+'.</div><div class="line"><span>'+names[s.b]+wear+'</span>'+colorSel('d',t('Cor de ','Color for ')+names[s.b])+'.</div><div class="line ask">'+pick('q',t('Pessoa','Person'),[names[s.a],names[s.b]],s.q)+'<span>'+wear+'</span><button data-step="5" class="answer" aria-live="polite" style="--tint:'+palette[top]+'">'+labels()[top]+' <small>'+pct(run.p[top])+'</small></button></div>';
 $('steps').innerHTML=steps().map((k,i)=>'<button data-step="'+i+'" '+(i===s.step?'aria-current="step"':'')+'><span>'+(i+1)+'</span>'+k+'</button>').join('');
}
function matrixCell(x,scale=1,extra=''){
 const a=Math.min(1,Math.abs(x)/scale);
 return '<i title="'+val(x)+'" style="--swatch:'+(x<0?'#f48b52':'#2756ed')+';--amt:'+(9+91*Math.sqrt(a))+'%" '+extra+'></i>';
}
function vector(a,limit=1){return '<div class="vec" style="--n:'+a.length+'">'+a.map((x,k)=>matrixCell(x,limit,k===s.i?'class="chosen"':'')).join('')+'</div>'}
function scaleHint(){
 return '<div class="legend"><span>'+t('Negativo','Negative')+'</span><i></i><span>'+t('Positivo','Positive')+'</span></div>';
}
function diagram(title,body,hint=''){
 return '<div class="plothead"><h3>'+title+'</h3>'+hint+'</div><div class="visual">'+body+'</div>';
}
function range(key,label,from,to,inc,v,id){
 return '<label class="range"><span>'+label+'<output id="'+key+'-out">'+id+'</output></span><input type="range" aria-label="'+label+'" data-key="'+key+'" min="'+from+'" max="'+to+'" step="'+inc+'" value="'+v+'"></label>';
}
const selToken=()=>pick('r',t('Token selecionado','Selected token'),rows,s.r);
const controls=()=>'<div class="flex knobs">'+pick('layer',t('Camada','Layer'),[1,2].map(x=>t('Camada ','Layer ')+x),s.layer)+pick('head',t('Cabeça','Head'),[1,2].map(x=>t('Cabeça ','Head ')+x),s.head)+'</div>';
function selectDim(max){
 return range('i',t('Componente','Component'),0,max-1,1,s.i,(s.i+1)+' / '+max)
}
function embeddings(){
 const a=model.weights, i=s.i;
 const cells=tokens.map((w,r)=>'<button data-pos="'+r+'" aria-pressed="'+(s.r===r)+'"><span class="tok"><small>'+(r+1)+'</small>'+w+'</span>'+vector(row(a.word,run.ids[r]),.65)+'<b>+</b>'+vector(row(a.pos,r),.45)+'<b>=</b>'+vector(row(run.emb,r),.75)+'</button>').join('');
 const lab='<div class="mheading"><span>Token</span><span>'+t('Palavra','Word')+'</span><span></span><span>'+t('Posição','Position')+'</span><span></span><span>'+t('Entrada','Input')+'</span></div>';
 const title=t('Uma palavra, dois vetores','One word, two vectors');
 const v=row(a.word,run.ids[s.r])[i],u=row(a.pos)[i];
 return [diagram(title,'<div class="embed">'+lab+cells+'</div>'+scaleHint()),
 headerText(t('Por que “usa” muda?','Why does “wears” change?'),t('Cada palavra vira um vetor de 16 números. O vetor de “usa” se repete, mas somamos a ele a posição. Selecione as linhas 2 e 8 para comparar.','Each word becomes a 16-number vector. The vector for “wears” repeats, but we add its position. Compare rows 2 and 8.'))+
 selectDim(D)+formula('<b>'+tokenLabel(s.r)+'</b> · '+t('entrada','input')+'['+(i+1)+']', val(v)+' + '+fmt(u,3)+' = '+val(v+u))];
}
function projections(){
 const j=s.i,i=s.head*K+j;
 const parts=[['q',t('Consulta','Query')],['k',t('Chave','Key')],['v',t('Valor','Value')]];
 const a=row(L.norm);
 const body='<div class="projection"><div class="qinput"><b>'+tokenLabel(s.r)+'</b>'+vector(a,2.5)+'<small>LayerNorm · 16</small></div>'+
 '<svg viewBox="0 0 600 60" preserveAspectRatio="none" aria-hidden="true"><path d="M300 0C300 32 100 25 100 60M300 0V60M300 0C300 32 500 25 500 60"/></svg><div class="qgrid">'+parts.map(([key,label])=>'<div class="q '+key+'"><strong>'+key.toUpperCase()+'</strong><span>'+label+'</span>'+vector(seg(L[key]),2.5)+'<small>'+key.toUpperCase()+'['+(j+1)+'] = '+val(seg(L[key])[j])+'</small></div>').join('')+'</div></div>';
 const ws=a.map((_,d)=>model.weights['q'+s.layer][d*D+i]);
 return [diagram(t('Projeções do token','Token projections'),body+scaleHint(),selToken()),
 headerText(t('O que cada vetor faz?','What does each vector do?'),t('A consulta procura informação. A chave indica o que pode combinar com ela. O valor carrega o conteúdo a misturar. Cada projeção usa pesos aprendidos.','The query looks for information. The key indicates a possible match. The value carries the content to mix. Each projection uses learned weights.'))+
 selectDim(K)+formula('Q = LayerNorm(X) W<sub>Q</sub>','Q['+(j+1)+'] = Σ xᵢ wᵢ = <b>'+val(dot(a,ws))+'</b>')+
 '<details><summary>'+t('Ver as 16 multiplicações','See all 16 products')+'</summary><div class="numbers">'+a.map((x,d)=>'<div>'+val(x)+' × '+fmt(ws[d],3)+' ≈ '+val(x*ws[d])+'</div>').join('')+'</div></details>'];
}
function attention(){
 const r=s.r,j=s.j;
 let table='<div class="heat"><div>Q / K</div>'+tokens.map((w,i)=>'<div class="col"><span>'+w+'</span></div>').join('');
 for(let a=0;a<8;a++){
  table+='<span class="rowlabel '+(a===r?'hot':'')+'">'+tokens[a]+'</span>';
  for(let b=0;b<8;b++){
   const v=H.a[a*8+b],locked=s.causal&&b>a;
   const name=tokenLabel(a)+' / '+tokenLabel(b)+' · '+(locked?t('bloqueado','masked'):pct(v));
   table+='<button data-cell="'+a+','+b+'" class="'+(locked?'masked':'')+'" aria-pressed="'+(r===a&&j===b)+'" title="'+name+'" aria-label="'+name+'" style="--alpha:'+(5+95*Math.sqrt(v))+'%;color:'+(v>.24?'white':'#2b4387')+'">'+(locked?'':v>=.005?Math.round(v*100):'·')+'</button>';
  }
 }
 table+='</div><div class="matrix-note">'+t('Pesos em % por linha. O ponto indica menos de 0,5%. As hachuras bloqueiam o futuro.','Row weights in %. Dots mean under 0.5%. Hatching masks future tokens.')+'</div>';
 const q=seg(L.q,r),k=seg(L.k,j),raw=dot(q,k),blocked=s.causal&&j>r;
 const score=H.scores[r*8+j],a=H.a[r*8+j];
 const scores=row(H.scores,r,8),mx=Math.max(...scores),den=sum(scores.map(x=>Math.exp(x-mx)));
 const eq=blocked?formula(t('Posição futura.','Future position.'),'score = −∞','softmax = 0%'):formula('Q · K = <b>'+val(raw)+'</b>',val(raw)+' / '+(s.scale?'√8':'1')+' / '+num(s.temp,1)+' + '+fmt(s.delta,1)+' ≈ '+val(score),'exp('+val(score-mx)+') / '+val(den)+' ≈ <b>'+pct(a)+'</b>');
 return [diagram(t('Matriz de atenção','Attention matrix'),table),
 headerText(tokenLabel(r)+' × '+tokenLabel(j),t('A linha é a consulta e a coluna é a chave. Cada uma tem 8 componentes. A softmax converte os escores da linha em pesos que somam 100%.','The row is the query and the column is the key. Both have 8 components. Softmax converts row scores to weights that sum to 100%.'))+eq+
 (blocked?'':range('delta',t('Ajuste nesta célula','Cell adjustment'),-12,12,.5,s.delta,num(s.delta,1)))+
 '<details><summary>'+t('De onde vêm os números?','Where do the numbers come from?')+'</summary><p>'+t('Multiplique as coordenadas de Q e K em pares e some os oito produtos. Dividir por √8 controla a escala antes da softmax.','Multiply matching coordinates of Q and K and sum the eight products. Dividing by √8 controls the scale before softmax.')+'</p><div class="numbers">'+q.map((x,i)=>'<div>'+val(x)+' × '+fmt(k[i],3)+' ≈ '+val(x*k[i])+'</div>').join('')+'</div><p>'+t('Subtraímos o maior escore da linha para calcular as exponenciais com estabilidade. Cada peso é a exponencial da célula dividida pela soma de todas as exponenciais da linha.','We subtract the largest row score before exponentiating for stability. Divide the selected exponential by the sum of all exponentials in the row.')+'</p></details>'];
}
function mixing(){
 const a=row(H.a,s.r,8),i=s.i,out=seg(L.concat)[i],v=tokens.map((_,j)=>seg(L.v,j)[i]);
 const body='<div class="mix"><div><b>Token</b><b>'+t('Peso','Weight')+'</b><b>V['+(i+1)+']</b><b>'+t('Produto','Product')+'</b></div>'+tokens.map((w,j)=>'<div><span>'+w+'</span><span class="fraction" style="--w:'+a[j]*100+'%">'+pct(a[j])+'</span><span>'+val(v[j])+'</span><span>'+val(v[j]*a[j])+'</span></div>').join('')+'<div><b>'+t('Soma','Sum')+'</b><b>100%</b><b></b><b>'+val(out)+'</b></div></div>';
 return [diagram(t('Soma ponderada','Weighted sum'),body,selToken()),headerText(t('O que passa adiante?','What goes forward?'),t('Cada peso multiplica um vetor V. A soma desses vetores dá a saída da cabeça. Mude o componente para ver cada uma das oito contas.','Each weight multiplies a V vector. Summing those vectors gives the head output. Change the component to inspect all eight sums.'))+selectDim(K)+formula('Z = A V','Z['+(i+1)+'] = Σ aⱼ Vⱼ = <b>'+val(out)+'</b>')+'<div class="strip">'+vector(seg(L.concat),2)+'</div>'];
}
function block(){
 const i=s.i,prev=row(L.prev),res=row(L.residual),out=row(L.out),ff=row(L.ff),result=row(L.result);
 const body='<div class="res">'+[[t('Entrada','Input'),prev],[t('Cabeças 1 e 2','Heads 1 & 2'),row(L.concat)],['× Wₒ',out],[t('Residual 1','Residual 1'),res],['FFN',ff],[t('Residual 2','Residual 2'),result]].map(([label,a])=>'<div><span>'+label+'</span>'+vector(a,2.2)+'<small>'+val(a[i])+'</small></div>').join('')+'</div>';
 return [diagram(t('Dentro da camada ','Inside layer ')+(s.layer+1),body+scaleHint(),selToken()),headerText(t('Duas conexões residuais','Two residual connections'),t('Juntamos as duas cabeças lado a lado e projetamos o resultado. Somamos a entrada. Uma rede de 24 unidades com ReLU processa a soma normalizada. Somamos de novo.','We concatenate the two heads and project the result. We add the input. A 24-unit ReLU network processes the normalized sum. We add the result again.'))+selectDim(D)+formula('R = X + ZWₒ',val(prev[i])+' + '+fmt(out[i],3)+' ≈ <b>'+val(res[i])+'</b>','Y = R + FFN(LayerNorm(R))',val(res[i])+' + '+fmt(ff[i],3)+' ≈ <b>'+val(result[i])+'</b>')];
}
function prediction(){
 const correct=s.q?s.d:s.c;
 const body='<div class="scores">'+[...run.p.keys()].sort((a,b)=>run.p[b]-run.p[a]).map(i=>'<div style="--tint:'+palette[i]+'"><span>'+labels()[i]+'</span><div><i style="width:'+run.p[i]*100+'%"></i></div><b>'+pct(run.p[i])+'</b></div>').join('')+'</div>';
 return [diagram(t('Próxima palavra','Next word'),body),headerText((top===correct?t('Acertou','Correct'):t('Errou','Mismatch'))+' · '+labels()[top],t('A última posição da segunda camada é normalizada e projetada em seis escores. A softmax final os converte em probabilidades. A cor esperada é ','The last position in layer two is normalized and projected to six scores. The final softmax converts them into probabilities. The expected color is ')+labels()[correct]+'.')+formula('logit = LayerNorm(Y₂) W + b','logit('+labels()[top]+') = '+val(run.logits[top]),'P('+labels()[top]+') ≈ <b>'+pct(run.p[top])+'</b>')+'<button class="btn wide" data-act="swap">'+icon('swap')+t('Trocar para ','Switch to ')+names[s.q?s.a:s.b]+'</button>'];
}
function about(){
 const info=model.stats;
 $('about').innerHTML='<h1>'+t('O modelo por dentro','Inside the model')+'</h1>'+
 headerText(t('Uma tarefa de memória','A memory task'),t('Treinei um pequeno Transformer causal para prever a cor de uma camiseta. Ele recebe oito tokens e escolhe uma de seis cores. Nomes e cores podem mudar. Cada nome aparece com uma única cor no contexto.','I trained a small causal Transformer to predict a shirt color. It reads eight tokens and selects one of six colors. Names and colors vary. Each person wears one color in a given context.'))+
 '<p>'+t('Cada palavra corresponde a um ID. Pontos não entram no modelo. As duas interfaces traduzem os mesmos IDs, então mudar o idioma preserva as contas.','Each word maps to an ID. Periods are omitted. Both interfaces translate the same IDs, so changing the interface language preserves the calculations.')+'</p>'+
 headerText(t('A arquitetura','Architecture'),t('Os vetores têm 16 dimensões. Cada um dos dois blocos tem duas cabeças de oito dimensões, normalização antes de cada subcamada, conexões residuais e uma rede de 24 unidades com ReLU. A saída usa a última posição após a normalização.','Each vector has 16 dimensions. Each of the two blocks uses two eight-dimensional heads, pre-normalization, residual connections and a 24-unit ReLU network. The output reads the last position after normalization.'))+
 formula('Attention(Q,K,V) = softmax(QKᵀ / √8 + M) V')+
 '<p>'+t('A máscara M vale zero até a posição atual e −∞ para posições futuras. Na etapa Atenção, ajuste uma célula para ver como isso redistribui o peso da linha. O ajuste é removido ao selecionar outra célula, camada ou cabeça. A temperatura atua nos escores de atenção das duas camadas. A softmax final permanece inalterada.','Mask M is zero through the current position and −∞ for future positions. Adjust a cell in Attention to redistribute row weights. Selecting another cell, layer or head clears the edit. Temperature affects both layers’ attention scores. The output softmax itself is unchanged.')+'</p>'+
 headerText(t('Treino e teste','Training and test'),t('Gerei 1.800 frases com seis nomes distintos disponíveis, seis cores e duas pessoas por frase. Reservei 200 combinações antes do treino. O modelo tem 4.022 parâmetros, treinados por 2.200 passos com AdamW. No teste sintético, acertou ','I generated 1,800 sequences from six names and six colors with two people per sequence. I held out 200 combinations before training. The 4,022 parameters were trained for 2,200 steps with AdamW. On the synthetic test it answered ')+(info.held-info.testErrors)+' / '+info.held+t(' casos com a configuração original. Isso mede a tarefa de associar nomes a cores dentro desta gramática.',' correctly with the default configuration. This measures name–color binding within this grammar.'))+
 '<p>'+t('O diagrama arredonda os valores. Os cálculos usam a precisão total dos pesos carregados. Para ver outro uso da atenção, experimente o classificador de sentimento em ','Displayed values are rounded. Calculations use the full precision of the stored weights. For an alternative use of attention, explore sentiment classification in ')+'<a href="https://guimesi.github.io/lab/inside-the-black-box/index.html?lang='+t('pt','en')+'">Inside the Black Box</a>.</p><a class="btn primary" href="#lab">'+t('Experimentar','Try it')+'</a>';
}
function draw(preserve=false){
 evaluate();
 const app=$('app'),what=preserve?document.activeElement?.dataset.key:null;
 const [fig,detail]=[embeddings,projections,attention,mixing,block,prediction][s.step]();
 const knobs=s.step>0&&s.step<5?(s.step===4?'<div class="knobs">'+pick('layer',t('Camada','Layer'),[1,2].map(x=>t('Camada ','Layer ')+x),s.layer)+'</div>':controls()):'';
 const next=s.step===5?t('Voltar ao início','Start over'):t('Próxima etapa','Next step');
 const note=s.delta&&s.step!==2?'<button class="bias" data-act="undo">'+t('Limpar ajuste de célula','Clear cell adjustment')+' ('+num(s.delta,1)+')</button>':'';
 const trick=s.step===0?'<button data-act="trick" class="trick">'+icon('eye')+t('Experimento · Induzir um erro','Experiment · Make it fail')+'</button>':s.step===2?'<div id="changed">'+(s.delta&&! (s.causal&&s.j>s.r)?changeNote()+'<button class="bias" data-act="undo">'+t('Desfazer ajuste','Undo adjustment')+'</button>':'<button class="trick" data-act="trick">'+icon('eye')+t('Induzir um erro','Make it fail')+'</button>')+'</div>':'';
 const guide=knobs+detail+trick+note+'<div class="forward"><button class="btn" data-step="'+Math.max(0,s.step-1)+'" '+(s.step===0?'hidden':'')+'>'+t('Anterior','Previous')+'</button><button class="btn primary" data-step="'+((s.step+1)%6)+'">'+next+'</button></div>';
 const bottom='<div class="flex settings"><h3>'+t('Experimentos','Experiments')+'</h3><label><input type="checkbox" data-key="causal" '+(s.causal?'checked':'')+'>'+t('Máscara causal','Causal mask')+'</label><label><input type="checkbox" data-key="scale" '+(s.scale?'checked':'')+'>'+t('Dividir por √8','Scale by √8')+'</label>'+range('temp',t('Temperatura','Temperature'),.3,3,.1,s.temp,num(s.temp,1))+'</div><p>'+t('Experimente desligar a máscara na etapa Atenção. As posições anteriores passam a ver o futuro. A temperatura altera a concentração dos pesos em todas as cabeças.','Turn off the mask in the Attention step. Earlier positions can now see future tokens. Temperature changes how concentrated the weights are across all heads.')+'</p>';
 intro();
 $('graphic').innerHTML=fig;
 // Keep the range element alive so an ongoing pointer drag remains continuous.
 const el=what&&document.activeElement?.type==='range'?document.activeElement:null;
 const place=(id,html)=>{
  if(el&&$(id).contains(el)){
   const tmp=document.createElement('div');tmp.innerHTML=html;
   const active=el.closest('.range'),newRange=tmp.querySelector('[data-key="'+what+'"]').closest('.range');
   active.querySelector('output').textContent=newRange.querySelector('output').textContent;
   if(id==='guide'){
    const changed=tmp.querySelector('#changed');if(changed)$('changed').innerHTML=changed.innerHTML;
    const m=tmp.querySelector('.math');if(m)$(id).querySelector('.math').innerHTML=m.innerHTML;
    const st=tmp.querySelector('.strip');if(st)$(id).querySelector('.strip').innerHTML=st.innerHTML;
    const de=tmp.querySelector('details');if(de)$(id).querySelector('details').innerHTML=de.innerHTML;
   }
  }else $(id).innerHTML=html;
 };
 place('guide',guide);place('below',bottom);
 if(what&&!el)app.querySelector('[data-key="'+what+'"]')?.focus({preventScroll:true});
}
function render(){
 const more=location.hash==='#model';
 header([['lab',t('Experimento','Playground')],['model',t('O modelo','The model')]],more?'model':'lab');
 $('play').hidden=more;$('about').hidden=!more;
 if(more)about();else draw();
}
function listeners(){
 $('play').onclick=e=>{
  const el=e.target.closest('button');if(!el)return;
  const {act,step,pos,cell}=el.dataset;
  if(step!==undefined){
   s.step=+step;s.i=0;
  }else if(pos!==undefined){s.r=+pos;s.delta=0}
  else if(cell){[s.r,s.j]=cell.split(',').map(Number);s.delta=0}
  else if(act==='reset')s=defaults();
  else if(act==='trick'){s={...defaults(),step:2,r:7,j:3,delta:12}}
  else if(act==='swap')s.q=1-s.q;
  else if(act==='undo')s.delta=0;
  draw();
  if(act==='trick'&&innerWidth<901)$('guide').scrollIntoView({block:'start'});
  if(step!==undefined&&innerWidth<780&&$('steps').getBoundingClientRect().top<0)$('steps').scrollIntoView({block:'start'});
  if(!e.detail){
   const query=step!==undefined?'[data-step="'+s.step+'"]':pos!==undefined?'[data-pos="'+pos+'"]':cell?'[data-cell="'+cell+'"]':'[data-act="'+act+'"]';
   document.querySelector(query)?.focus({preventScroll:true});
  }
 };
 $('play').oninput=e=>{
  const el=e.target,k=el.dataset.key;
  if(!k)return;
  const last=s[k];s[k]=el.type==='checkbox'?el.checked:+el.value;
  if(k==='c'&&s.c===s.d)s.d=last;if(k==='d'&&s.d===s.c)s.c=last;
  if(['layer','head','r'].includes(k)||(k==='causal'&&s.causal&&s.j>s.r))s.delta=0;
  draw(true);
 };
}
async function start(){
 const response=await fetch('./weights.json');if(!response.ok)throw Error('weights');
 model=await response.json();listeners();boot();
}
start().catch(e=>{$('loading').hidden=false;$('loading').textContent='Recarregue para tentar novamente. / Reload to try again.';console.error(e)});
