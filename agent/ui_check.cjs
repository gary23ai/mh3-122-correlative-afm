const vm=require('vm'),assert=require('assert'),fs=require('fs');
const doc=fs.readFileSync(process.argv[2],'utf8'),nodes={};
const ctx=vm.createContext({
 document:{getElementById:(s)=>nodes[s]??={replaceChildren(...xs){this.opts=xs;this.value=xs[0].value},stepUp(){if(+this.value<this.max)this.value++},stepDown(){if(+this.value>1)this.value--}}},
 Option:function(label,value){this.label=label;this.value=value}});
vm.runInContext(doc.split('<script>')[1].split('</script>')[0],ctx);
let steps=0,receipts=0;
for(let run of nodes.run.opts){
 nodes.run.value=run.value;nodes.run.onchange();
 for(let item of nodes.case.opts)for(let agent of nodes.arm.opts){
  nodes.case.value=item.value;nodes.arm.value=agent.value;nodes.case.onchange();
  for (let i=1;i<=nodes.pos.max;i++){
   nodes.pos.value=i;nodes.pos.oninput();
   for(let j of ['opts','summary'])assert(!/undefined|NaN/.test(nodes[j].innerHTML));
   for(let j of ['stepname','effect','info'])assert(!/undefined|NaN/.test(nodes[j].textContent));
   if(nodes.raw.textContent.startsWith('{')){assert(JSON.parse(nodes.raw.textContent).case_id===item.value);receipts++}
   steps++;
  }
 }
}
assert.equal(receipts,134);console.log({steps,receipts});
