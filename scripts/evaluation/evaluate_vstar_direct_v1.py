#!/usr/bin/env python3
"""Direct-answer V* baseline for the native Qwen2.5-VL model."""
from __future__ import annotations
import argparse, json, re, time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--labels',type=Path,required=True); ap.add_argument('--image-root',type=Path,required=True)
    ap.add_argument('--model',type=Path,required=True); ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--limit',type=int,default=0); ap.add_argument('--max-new-tokens',type=int,default=64)
    # Keep the established lower bound while allowing the ERGO-style
    # 16384 visual-token ceiling: 16384 * 28 * 28 = 12,845,056 pixels.
    ap.add_argument('--min-pixels',type=int,default=200704); ap.add_argument('--max-pixels',type=int,default=12845056)
    a=ap.parse_args(); rows=[json.loads(x) for x in a.labels.read_text(encoding='utf-8').splitlines() if x.strip()]
    if a.limit: rows=rows[:a.limit]
    processor=AutoProcessor.from_pretrained(str(a.model),trust_remote_code=True,use_fast=False,min_pixels=a.min_pixels,max_pixels=a.max_pixels)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(str(a.model),torch_dtype=torch.bfloat16,device_map={'':0},trust_remote_code=True).eval()
    out=[]; started=time.monotonic()
    for i,row in enumerate(rows,1):
        label=str(row['label']).strip().upper(); text=str(row['text'])
        image=Image.open(a.image_root/str(row['image'])).convert('RGB')
        messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':text+'\nAnswer with only the option letter (A, B, C, D, E, or F).'}]}]
        prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        image_inputs,video_inputs=process_vision_info(messages)
        inputs=processor(text=[prompt],images=image_inputs,videos=video_inputs,padding=True,return_tensors='pt').to(model.device)
        with torch.inference_mode(): generated=model.generate(**inputs,max_new_tokens=a.max_new_tokens,do_sample=False)
        response=processor.batch_decode(generated[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0].strip()
        match=re.search(r'\b([A-F])\b',response.upper()); pred=match.group(1) if match else None
        out.append({'question_id':str(row.get('question_id',i-1)),'reference':label,'prediction':pred,'correct':pred==label,'response':response})
        if i==1 or i%10==0 or i==len(rows): print(f'completed={i}/{len(rows)} accuracy={sum(x["correct"] for x in out)/i:.4f} rate={i/max(time.monotonic()-started,1e-6):.3f}/s',flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in out)+'\n',encoding='utf-8')
    print(json.dumps({'status':'complete','rows':len(out),'accuracy':sum(x['correct'] for x in out)/max(len(out),1),'output':str(a.output)},ensure_ascii=False),flush=True)
if __name__=='__main__': main()
