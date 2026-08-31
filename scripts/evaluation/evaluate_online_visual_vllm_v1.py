#!/usr/bin/env python3
"""SER OnlineVisualRollout evaluation using a vLLM OpenAI-compatible actor."""
from __future__ import annotations
import argparse,json,os,sys,time
from pathlib import Path
from typing import Any
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'framework'))
from online_visual.backends import OpenAICompatibleBackend
from online_visual.online_rollout import OnlineVisualRollout
from online_visual.reward_judge import ExternalVisionRewardJudge

def main():
 p=argparse.ArgumentParser(); p.add_argument('--labels',type=Path,required=True); p.add_argument('--image-root',type=Path,required=True); p.add_argument('--base-url',required=True); p.add_argument('--served-model',required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--judge-model',required=True); p.add_argument('--judge-api-key-env',default='SILICONFLOW_API_KEY'); p.add_argument('--limit',type=int,default=0); p.add_argument('--max-new-tokens',type=int,default=256); p.add_argument('--action-max-new-tokens',type=int,default=192); p.add_argument('--answer-max-new-tokens',type=int,default=512); p.add_argument('--max-crops',type=int,default=3); p.add_argument('--temperature',type=float,default=0.0); p.add_argument('--top-p',type=float,default=1.0); p.add_argument('--seed',type=int,default=None); p.add_argument('--do-sample',action='store_true'); a=p.parse_args()
 rows=[json.loads(x) for x in a.labels.read_text(encoding='utf-8').splitlines() if x.strip()]; rows=rows[:a.limit] if a.limit else rows
 thinking_env=os.getenv('SER_VLLM_ENABLE_THINKING','').strip().lower(); extra_body={'chat_template_kwargs': {'enable_thinking': thinking_env in {'1','true','yes'}}} if thinking_env in {'0','1','false','true','no','yes'} else {}; backend=OpenAICompatibleBackend(a.base_url,a.served_model,image_format=os.getenv('SER_VLLM_IMAGE_FORMAT','PNG'),image_jpeg_quality=int(os.getenv('SER_VLLM_IMAGE_JPEG_QUALITY','85')),max_retries=int(os.getenv('SER_VLLM_MAX_RETRIES','5')),retry_backoff_s=float(os.getenv('SER_VLLM_RETRY_BACKOFF_S','1.0')),extra_body=extra_body); judge=ExternalVisionRewardJudge(a.judge_model,api_key_env=a.judge_api_key_env); rollout=OnlineVisualRollout(backend,max_turns=2,max_new_tokens=a.max_new_tokens,action_max_new_tokens=a.action_max_new_tokens,answer_max_new_tokens=a.answer_max_new_tokens,max_crops=a.max_crops,generation_kwargs={'temperature':a.temperature,'do_sample':a.do_sample,'top_p':a.top_p,**({'seed': a.seed} if a.seed is not None else {})}); out=[]; started=time.monotonic()
 for i,row in enumerate(rows,1):
  label=str(row['label']).strip().upper(); text=str(row['text']); image=Image.open(a.image_root/str(row['image'])).convert('RGB'); ref=f'{label}. {next((x.strip() for x in text.splitlines() if x.strip().startswith(f"({label})")),label)}'
  result=rollout.run(str(row.get('question_id',i-1)),image,text,ref,reward_fn=lambda **kw: judge.score(**kw)); c=result.reward_components; payload=result.trajectory.to_dict(); payload.update({'question_id':str(row.get('question_id',i-1)),'question':text,'reference':ref,'answer':result.answer,'evidence':result.evidence,'judge_answer_score':float(c.answer) if c else None,'judge_evidence_score':float(c.evidence) if c else None,'judge_format_score':float(c.format) if c else None}); out.append(payload)
  if i==1 or i%10==0 or i==len(rows): print(f'completed={i}/{len(rows)} rate={i/max(time.monotonic()-started,1e-6):.3f}/s',flush=True)
 a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in out)+'\n',encoding='utf-8'); print(f'status=complete output={a.output} rows={len(out)}',flush=True)
if __name__=='__main__': main()
