export default function ({parentElement, data, setTriggerValue}) {
  const root = parentElement.querySelector('.compare');
  const key = 'sportai:bookmarks:1';
  const labels = ['П1','Х','П2'];
  let saved = root.saved || new Set();
  try { saved = new Set(JSON.parse(localStorage.getItem(key) || '[]')); } catch {}
  root.saved = saved;
  const state = root.state ||= {mode:0, sort:0, limit:12};
  const started = performance.now();
  const esc = x => String(x ?? '').replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const money = x => x == null ? '—' : x.toFixed(2);
  const percent = x => Math.round(x*100)+'%';
  const eligible = m => m.ev != null && !m.warning;
  const ev = m => m.ev != null && m.warning ? '<b class="caution" title="'+esc(m.warning)+'">Проверить</b>' : m.ev == null ? '<b class="dim">—</b>' :
    '<b class="'+(m.ev>0?'positive':'negative')+'">'+(m.ev>0?'+':'')+(100*m.ev).toFixed(1).replace('.',',')+'%</b>';
  const logo = (m,i) => '<span class="badge">'+esc(m.names[i].slice(0,1))+
    (m.badges[i]?'<img alt="" referrerpolicy="no-referrer" loading="lazy" src="'+esc(m.badges[i])+'">':'')+'</span>';
  const team = (m,i) => '<span class="team" title="'+esc(m.names[i])+'">'+logo(m,i)+'<span>'+esc(m.names[i])+'</span></span>';
  const bookmark = m => '<button class="fav" data-save="'+m.id+'" aria-label="Избранное · '+esc(m.names.join(' — '))+
    '" aria-pressed="'+saved.has(m.id)+'"><svg viewBox="0 0 24 24"><path d="M6 4Q6 3 7 3H17Q18 3 18 4V21L12 17L6 21Z"/></svg></button>';
  function tile(m) {
    const prob = percent(m.p[m.k]);
    return '<article class="tile"><button class="open" data-open="'+m.id+'">'+
      '<span class="meta">'+esc(m.start)+' · '+esc(m.league)+'</span>'+
      '<span class="mid"><span class="teams">'+team(m,0)+team(m,1)+'</span>'+
      '<span class="ring" style="--p:'+prob+'"><span><strong>'+prob+'</strong>'+labels[m.k]+'</span></span></span>'+
      '<span class="source">'+esc(m.source)+(m.price?' · '+esc(m.book):' · нет свежей цены')+'</span>'+
      (m.price?'<span class="stamp">Получено '+esc(m.received)+(m.updated?' · Линия '+esc(m.updated):' · Время линии неизвестно')+'</span>':'')+
      (m.warning?'<span class="caution">'+esc(m.warning)+'</span>':'')+
      '<span class="bottom"><span>Кэф.<b>'+money(m.price)+'</b></span><span>Честный<b>'+money(m.fair)+'</b></span>'+
      '<span>Ожидание'+ev(m)+'</span></span></button>'+bookmark(m)+'</article>';
  }
  function row(m) {
    const rates=m.p.map((p,i)=>'<span>'+labels[i]+' '+percent(p)+'</span>').join('');
    const bars=m.p.map(p=>'<i style="flex:'+p+'"></i>').join('');
    return '<article class="match"><button class="open" data-open="'+m.id+'"><span class="time">'+esc(m.start)+'</span>'+
      '<span class="pair">'+team(m,0)+'<span class="dash">–</span>'+team(m,1)+'</span>'+
      '<span class="chances"><span class="rates">'+rates+'</span><span class="bar">'+bars+'</span></span>'+
      '<span class="price">'+labels[m.k]+' · '+money(m.price)+'<small>'+esc(m.source)+'</small></span>'+
      '<span class="expect">'+ev(m)+'</span></button>'+bookmark(m)+'</article>';
  }
  function draw(){
    const now=data.now+(performance.now()-started)/1000;
    const rows=data.matches.filter(m=>m.kickoff>now).map(m=>m.expires<=now?{...m,price:null,ev:null,warning:"",source:m.market?"Архив линии":m.source}:m);
    const groups=[rows,rows.filter(m=>eligible(m)&&m.ev>0),rows.filter(m=>saved.has(m.id)),rows.filter(m=>!m.market),rows.filter(m=>m.market)];
    const list=groups[state.mode].slice();
    const score=m=>m.p[m.k];
    if(state.sort===0) list.sort((a,b)=>Number(a.market)-Number(b.market)||Number(!!b.price)-Number(!!a.price)||score(b)-score(a));
    if(state.sort===1) list.sort((a,b)=>score(b)-score(a));
    if(state.sort===2) list.sort((a,b)=>(eligible(b)?b.ev:-2)-(eligible(a)?a.ev:-2));
    const best=list.slice(0,3);
    const buttons=['Все','EV > 0','Избранное','Модель','Рынок'].map((n,i)=>'<button data-mode="'+i+'" aria-pressed="'+(i===state.mode)+'">'+n+' <span>'+groups[i].length+'</span></button>').join('');
    root.innerHTML='<div class="tools"><div class="tabs">'+buttons+'</div><select aria-label="Сортировка">'+
      ['По умолчанию','По вероятности','По ожиданию'].map((s,i)=>'<option '+(i===state.sort?'selected':'')+'>'+s+'</option>').join('')+'</select></div>'+
      (list.length?'<div class="tiles">'+best.map(tile).join('')+'</div>'+
        '<div class="headline"><strong>Баланс исходов</strong><span><i></i> П1　<i></i> Х　<i></i> П2</span></div>'+
        '<div class="matches">'+list.slice(0,state.limit).map(row).join('')+'</div>'+
        (list.length>state.limit?'<button class="more">Показать ещё · '+(list.length-state.limit)+'</button>':''):
        '<p>'+(state.mode===2?'Нажмите на закладку у матча, чтобы сохранить его в этом браузере.':state.mode===1?'Нет положительных оценок EV, прошедших проверки.':'В этой группе пока нет матчей.')+'</p>')+
      '<footer>«Модель» включает смешанные прогнозы. «Рынок» показывает только линию. EV — расчёт по коэффициенту и вероятности, без гарантии прибыли. При EV от +20%, неполной истории команд или неизвестном времени линии нужна проверка.</footer>';
    root.querySelectorAll('img').forEach(img=>{
      img.onload=()=>img.parentElement.classList.add('loaded');
      img.onerror=()=>img.remove();
      if(img.complete && img.naturalWidth) img.onload();
    });
  }
  root.onclick=e=>{
    const btn=e.target.closest('button');
    if(!btn)return;
    if(btn.dataset.open){setTriggerValue('open',btn.dataset.open);return}
    const id=btn.dataset.save;
    const scroll=root.querySelector('.tiles')?.scrollLeft||0;
    if(id){
      if(saved.has(id))saved.delete(id);else saved.add(id);
      try{localStorage.setItem(key,JSON.stringify([...saved].slice(-500)))}catch{}
    } else if(btn.hasAttribute('data-mode')){state.mode=Number(btn.dataset.mode);state.limit=12}
    else if(btn.classList.contains('more'))state.limit+=12;
    draw();
    if(id&&root.querySelector('.tiles'))root.querySelector('.tiles').scrollLeft=scroll;
  };
  root.onchange=e=>{state.sort=e.target.selectedIndex;state.limit=12;draw()};
  draw();
  const deadlines=[...new Set(data.matches.flatMap(m=>[m.expires,m.kickoff]).filter(t=>t>data.now).map(Math.ceil))];
  const timers=deadlines.map(t=>setTimeout(draw,(t-data.now)*1000+100));
  return ()=>timers.forEach(clearTimeout);
}
