"""Qwen3 paired decoding benchmark with pre-staged local weights.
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
 ("prose","Write a 300-word field report on how people use a small urban park in the morning. Describe several specific observations in plain prose.")]
def test(root):
 import os,time,copy,gc,hashlib,sys,platform
 import torch,transformers,bitsandbytes as bnb
 from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig, GenerationConfig
 import itertools
 torch.manual_seed(2026)
 print("Device",torch.cuda.get_device_name(),torch.__version__,transformers.__version__,flush=True)
 tok,dtok=[AutoTokenizer.from_pretrained(folder,local_files_only=True) for folder in root]
 assert tok.get_vocab()==dtok.get_vocab()
 print("Same token maps",flush=True)
 common=dict(device_map={"":0},dtype=torch.bfloat16,attn_implementation="sdpa",local_files_only=True)
 def load(index,quant=False):
  gc.collect();torch.cuda.synchronize()
  baseline=torch.cuda.memory_allocated()
  kw=dict(common)
  if quant:kw["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=False)
  m=AutoModelForCausalLM.from_pretrained(root[index],**kw).eval()
  assert all(x.device.type=="cuda" for x in m.parameters())
  quant_layers=[x for x in m.modules() if isinstance(x,bnb.nn.Linear4bit)]
  if quant:assert quant_layers and all(x.weight.quant_state is not None for x in quant_layers)
  gc.collect();torch.cuda.synchronize()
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
 calls=[0]
 def hook(module,inputs):
  calls[0]+=1
 handle=target.register_forward_pre_hook(hook)
 @torch.inference_mode()
 def generate(k,inputs,n):
  a=arms[k]
  target.generation_config=conf()
  if a is not None:a.generation_config=conf()
  gc.collect(); calls[0]=0
  torch.cuda.synchronize()
  start=time.perf_counter_ns()
  seq=target.generate(**inputs,assistant_model=a,do_sample=False,eos_token_id=None,min_length=0,min_new_tokens=None,max_new_tokens=n,use_cache=True,pad_token_id=tok.pad_token_id)
  torch.cuda.synchronize()
  elapsed=time.perf_counter_ns()-start
  y=seq[0,inputs["input_ids"].shape[1]:].tolist()
  assert len(y)==n and calls[0]>0
  return dict(arm=k,ns=elapsed,main_calls=calls[0],ids=y,early_end=any(x in end_ids for x in y[:-1]))
 for k in "ABC":
  g=generate(k,prompt("Write 20 lines of example Python code for reading text."),20)
  print("Warm",k,g['main_calls'],g['ns'],flush=True)
 rows=[];orders=list(itertools.permutations("ABC"))
 inputs=[prompt(p) for _,p in PROMPTS]
 for rep in range(2):
  for j in (range(len(PROMPTS)) if rep==0 else reversed(range(len(PROMPTS)))):
   seq=orders[j%6];seq=seq if not rep else tuple(reversed(seq))
   for rank,k in enumerate(seq):
    g=generate(k,inputs[j],64)
    g.update(p=j+1,category=PROMPTS[j][0],rep=rep+1,order=rank+1,input_tokens=inputs[j].input_ids.shape[1])
    rows.append(g)
   print("MEASURE",rep+1,j+1,[(a["arm"],a["ns"],a["main_calls"],a["early_end"]) for a in rows[-3:]],flush=True)
 handle.remove()
 return dict(revisions=MODELS,revision_source="Expected checkpoint IDs. Local files supplied by the operator, version not independently verified.",hardware=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=str(torch.__version__),bitsandbytes=bnb.__version__,transformers=transformers.__version__,weights={"target":tw,"bf":bw,"nf":nw},prompts=PROMPTS,rows=rows)
def main(root):
 r=test(root)
 f=Path("result.json")
 if f.exists():f=Path("result-"+str(__import__("time").time_ns())+".json")
 f.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf8")
 print('COMPLETE',f,len(r["rows"]))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=model_folder, required=True, help="Local Qwen3-4B model directory")
    parser.add_argument("--draft", type=model_folder, required=True, help="Local Qwen3-0.6B model directory")
    args = parser.parse_args()
    if args.target == args.draft:
        parser.error("Provide two distinct model folders.")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    main([args.target, args.draft])
