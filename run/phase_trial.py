"""Qwen3 paired decoding benchmark with pre-staged local weights.
CUDA intervals cover top-level forward calls on the current stream, including
host launch gaps. The first target forward includes prompt processing and,
in assisted mode, candidate verification. It is NOT a time-to-first-token.
Generation code: Transformers 4.57.3, generation/utils.py and generation/candidate_generator.py.
Provide the two checkpoints listed in MODELS and a CUDA device.
"""
import argparse
import json
import os
from pathlib import Path

def model_folder(value):
    folder = Path(value).expanduser().resolve()
    if not (folder / "config.json").is_file() or not any(folder.glob("*.safetensors")):
        raise argparse.ArgumentTypeError(f"Missing config.json or model weights in {folder}")
    return str(folder)

MODELS=[("Qwen/Qwen3-4B","1cfa9a7208912126459214e8b04321603b3df60c"),("Qwen/Qwen3-0.6B","c1899de289a04d12100db370d81485cdf75e47ca")]
PROMPTS=[
 ("format","Generate CSV only, no code fences. Continue with rows 004 through 035 following the exact pattern:\nid,item,location\n001,box-001,rack-001\n002,box-002,rack-002\n003,box-003,rack-003"),
 ("code","Write a complete Python function that reads a CSV of orders, skips missing prices, groups by product and exports a sorted report. Include a usage example and tests."),
 ("prose","Describe the preparation of a community theatre on opening night. Write four detailed paragraphs about what the stage manager sees and hears."),
 ("format","Output 30 raw JSON Lines without comments. Each must have keys name, status, source. Continue this pattern from file_03:\n{\"name\":\"file_01\",\"status\":\"new\",\"source\":\"batch\"}\n{\"name\":\"file_02\",\"status\":\"new\",\"source\":\"batch\"}"),
 ("code","Write a Python implementation of a bounded LRU cache with get, put and clear using OrderedDict. Add clear docstrings, type hints and three examples."),
 ("prose","Write a 300-word letter from the curator of a small natural history museum to a donor about a new exhibition of seashells."),
 ("format","Write a Markdown table, no other text. Make a row for each number from 1 to 30. Continue in the same format:\n| Index | Label | State |\n| --- | --- | --- |\n| 1 | unit-1 | ready |\n| 2 | unit-2 | ready |"),
 ("code","Implement a small Python command-line tool with argparse that recursively finds duplicate filenames in a directory. Include error handling and a sample invocation."),
 ("prose","In about 300 words, explain to an interested beginner how the sounds of a field recording change as a train enters a station and stops."),
 ("format","Return only SQL statements. Write the next 25 lines following this pattern, starting at 103:\nINSERT INTO seats VALUES (101, 'A101', 'free');\nINSERT INTO seats VALUES (102, 'A102', 'free');"),
 ("code","Write a reusable Python module to load a list of JSON objects, check required fields, and save invalid records with line numbers. Include test cases."),
 ("prose","Write a 300-word field report on how people use a small urban park in the morning. Describe several specific observations in plain prose."),
 ("format","Return YAML only. Continue this list with stations 03 through 28. Keep the fields and indentation identical.\n- station: S01\n  gate: G01\n  open: true\n- station: S02\n  gate: G02\n  open: true"),
 ("code","Create a JavaScript module with a debounce function and a cancellation method. Explain timer cleanup in comments, then include a usage example and unit tests."),
 ("prose","Write a 300-word first-person account of a night shift at a coastal lighthouse during a storm. Describe the sounds inside the tower and the changing beam."),
 ("format","Output just the following sequence of XML elements, starting at 003 and ending at 035. Follow this template exactly.\n<lamp id=\"001\" zone=\"A\">off</lamp>\n<lamp id=\"002\" zone=\"A\">off</lamp>"),
 ("code","Write a complete Java class implementing a FIFO queue using two stacks, including empty queue errors and a main method that demonstrates all operations."),
 ("prose","In 300 words, guide a first-time visitor through the process of making a hand-bound notebook in a small workshop. Describe the tools and the texture of the paper."),
 ("format","Write only INI sections 03 through 30, one blank line between sections. Follow this pattern exactly.\n[sensor_01]\nname=room_01\nmode=auto\n\n[sensor_02]\nname=room_02\nmode=auto"),
 ("code","Implement a Go program that walks a folder of text files and prints the most frequent words. Handle unreadable files and include a test of the counting function."),
 ("prose","Write a 300-word dialogue between an apprentice and a piano tuner preparing a concert hall. Let the apprentice ask about the craft and the acoustics."),
 ("format","Continue this numbered checklist from 3 to 35, keeping the same format and returning only the new lines.\n1. [ ] Check shelf 1 and record its label.\n2. [ ] Check shelf 2 and record its label."),
 ("code","Provide a Rust implementation of a small library that parses tab-separated inventory records, returns descriptive errors and includes several unit tests for malformed lines."),
 ("prose","Compose a 300-word magazine profile of the person who repairs the clocks at a busy railway station. Include a short interview and a scene at midday.")]

# Every row assigns a distinct permutation to each category within one triplet.
BLOCKS=[("ABC","BCA","CAB"),("BCA","CAB","ABC"),("CAB","ABC","BCA"),
        ("ACB","CBA","BAC"),("CBA","BAC","ACB"),("BAC","ACB","CBA"),
        ("ABC","BCA","CAB"),("BAC","ACB","CBA")]
def plan(rounds):
 import random
 if rounds not in (1,2): raise ValueError("rounds must be 1 or 2")
 indices=list(range(len(PROMPTS)))
 random.Random(20261223).shuffle(indices)
 for rep in range(rounds):
  for j in (indices if rep==0 else indices[::-1]):
   order=BLOCKS[j//3][j%3]
   yield rep+1,j,order if rep==0 else order[::-1]


def test(root, rounds:int):
 import time,gc
 started=time.perf_counter_ns()
 stage_ns={}
 import torch,transformers,bitsandbytes as bnb
 from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig, GenerationConfig

 torch.manual_seed(2026)
 print("Device",torch.cuda.get_device_name(),torch.__version__,transformers.__version__,flush=True)
 stage_ns["imports_init"]=time.perf_counter_ns()-started
 t0=time.perf_counter_ns()
 tok,dtok=[AutoTokenizer.from_pretrained(folder,local_files_only=True) for folder in root]
 assert tok.get_vocab()==dtok.get_vocab()
 stage_ns["tokenizers"]=time.perf_counter_ns()-t0
 print("Same token maps",flush=True)
 common=dict(device_map={"":0},dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
 def load(index,quant=False):
  gc.collect();torch.cuda.synchronize()
  t0=time.perf_counter_ns()
  baseline=torch.cuda.memory_allocated()
  kw=dict(common)
  if quant:kw["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=False)
  m=AutoModelForCausalLM.from_pretrained(root[index],**kw).eval()
  assert all(x.device.type=="cuda" for x in m.parameters())
  quant_layers=[x for x in m.modules() if isinstance(x,bnb.nn.Linear4bit)]
  if quant:assert quant_layers and all(x.weight.quant_state is not None for x in quant_layers)
  gc.collect();torch.cuda.synchronize()
  key="load_"+("target" if index==0 else ("nf" if quant else "bf"))
  stage_ns[key]=time.perf_counter_ns()-t0
  footprint=dict(cuda_allocated_delta_B=torch.cuda.memory_allocated()-baseline,param_and_buffer_B=m.get_memory_footprint(),nf4_layers=len(quant_layers),device=str(m.device))
  print("Loaded",index,quant,footprint,flush=True)
  return m,footprint
 target,tw=load(0); bf,bw=load(1); nf,nw=load(1,True)
 end_ids=set(target.generation_config.eos_token_id if isinstance(target.generation_config.eos_token_id,list) else [target.generation_config.eos_token_id])
 arms=dict(A=None,B=bf,C=nf)
 def prompt(text):
  s=tok.apply_chat_template([{"role":"user","content":text}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
  return tok(s,add_special_tokens=False,return_tensors="pt").to("cuda")
 def conf():
  return GenerationConfig(do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=None,forced_eos_token_id=None,bos_token_id=tok.bos_token_id,use_cache=True,num_beams=1,num_assistant_tokens=4,num_assistant_tokens_schedule="constant",assistant_confidence_threshold=0.0,temperature=1.0,top_k=50,top_p=1.0)
 # Materialize CUDA events in advance, outside all measured requests.
 pool=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(512)]
 for e,f in pool:
  e.record(); f.record()
 torch.cuda.synchronize()
 trace=[]
 active=[]
 def pre(module, args):
  assert not active
  e,f=pool[len(trace)]
  active.append((module,e,f))
  e.record()
 def post(module,args,output):
  m,e,f=active.pop()
  f.record()
  assert m is module
  trace.append(("T" if module is target else "D",e,f))
 handles=[]
 for module in (target,bf,nf):
  handles.extend((module.register_forward_pre_hook(pre),module.register_forward_hook(post)))
 @torch.inference_mode()
 def generate(k,inputs,n):
  a=arms[k]
  target.generation_config=conf()
  if a is not None:a.generation_config=conf()
  gc.collect(); trace.clear()
  torch.cuda.synchronize()
  start=time.perf_counter_ns()
  seq=target.generate(**inputs,assistant_model=a,do_sample=False,eos_token_id=None,min_length=0,min_new_tokens=None,max_new_tokens=n,use_cache=True,pad_token_id=tok.pad_token_id)
  torch.cuda.synchronize()
  elapsed=time.perf_counter_ns()-start
  y=seq[0,inputs["input_ids"].shape[1]:].tolist()
  calls=[(tag,round(e.elapsed_time(f)*1_000_000)) for tag,e,f in trace]
  ts=[ns for tag,ns in calls if tag=="T"]
  ds=[ns for tag,ns in calls if tag=="D"]
  assert len(y)==n and ts and not active
  assert (len(ts)==n and not ds) if k=="A" else bool(ds)
  assert all(ns>0 for tag,ns in calls)
  return dict(arm=k,ns=elapsed,main_calls=len(ts),draft_calls=len(ds),
              target_ns=sum(ts),draft_ns=sum(ds),first_target_ns=ts[0],
              first_draft_ns=ds[0] if ds else 0,forward_trace_ns=calls,
              ids=y,early_end=any(x in end_ids for x in y[:-1]))
 warmup=[]
 for k in "ABC":
  g=generate(k,prompt("Write 20 lines of example Python code for reading text."),20)
  warmup.append(g)
  stage_ns["warmup_generate_"+k]=g["ns"]
  print("Warm",k,g['main_calls'],g['draft_calls'],g['ns'],flush=True)
 rows=[]
 t0=time.perf_counter_ns()
 inputs=[prompt(p) for _,p in PROMPTS]
 torch.cuda.synchronize()
 stage_ns["encode_inputs"]=time.perf_counter_ns()-t0
 for rep,j,seq in plan(rounds):
  for rank,k in enumerate(seq):
   g=generate(k,inputs[j],64)
   g.update(p=j+1,category=PROMPTS[j][0],rep=rep,order=rank+1,input_tokens=inputs[j].input_ids.shape[1])
   rows.append(g)
  print("MEASURE",rep,j+1,[(a["arm"],a["ns"],a["main_calls"],a["draft_calls"],a["early_end"]) for a in rows[-3:]],flush=True)
 for h in handles:h.remove()
 return dict(revisions=MODELS,revision_source="Expected checkpoint IDs. Local files supplied by the operator, version not independently verified.",hardware=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=str(torch.__version__),bitsandbytes=bnb.__version__,transformers=transformers.__version__,weights={"target":tw,"bf":bw,"nf":nw},prompts=PROMPTS,rows=rows,rounds=rounds,stage_ns=stage_ns,warmup=warmup,forward_time_method="current stream CUDA events rounded to ns, T target, D draft",seed=2026,order_seed=20261223,worker_elapsed_ns=time.perf_counter_ns()-started)
def main(root, rounds:int=2):
 expected=[(rep,j+1,k,rank+1) for rep,j,seq in plan(rounds) for rank,k in enumerate(seq)]
 f=Path("result.json")
 if f.exists():raise FileExistsError("Keep existing result.json; choose a fresh run directory.")
 r=test(root, rounds)
 assert [(x['rep'],x['p'],x['arm'],x['order']) for x in r['rows']]==expected
 with f.open('x',encoding="utf8") as output:json.dump(r,output,ensure_ascii=False,indent=1)
 print('COMPLETE',f,len(r["rows"]))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=model_folder, required=True, help="Local Qwen3-4B model directory")
    parser.add_argument("--draft", type=model_folder, required=True, help="Local Qwen3-0.6B model directory")
    parser.add_argument("--rounds", type=int, default=2, choices=(1,2))
    args = parser.parse_args()
    if args.target == args.draft:
        parser.error("Provide two distinct model folders.")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    main([args.target, args.draft], args.rounds)
