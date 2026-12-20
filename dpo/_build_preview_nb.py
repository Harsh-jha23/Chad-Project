"""Builds dpo/preview_pairs.ipynb (via nbformat). Judge/rewriter = gpt-5.4-mini, reasoning none,
NO fallback (so we KNOW it's gpt-5.4-mini). Routing: provoked(curse/cocky/roast) -> savage one-liner
rewrite; calc -> deterministic gold; else -> tight neutral pick+polish."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()
C = []

C.append(nbf.v4.new_markdown_cell(
    "# DPO pair preview — v4_3 | judge = **gpt-5.4-mini (reasoning none)**\n"
    "provoked → fresh savage one-liner (`savage_pair`) · calc → deterministic gold · "
    "else → tight neutral pick+polish. chosen vs rejected = the DPO pair."))

C.append(nbf.v4.new_code_cell(
    "import os, sys, json\n"
    "from pathlib import Path\n"
    "ROOT = Path.cwd()\n"
    "while not (ROOT/'train_tpu.py').exists() and ROOT != ROOT.parent: ROOT = ROOT.parent\n"
    "sys.path.insert(0, str(ROOT/'scripts')); sys.path.insert(0, str(ROOT/'dpo'))\n"
    "import dpo_lib as D\n"
    "model, cfg, tok = D.load_model(str(ROOT/'sft_v4_final'/'best (1).pt'), str(ROOT/'artifacts'/'tokenizer.json'))\n"
    "ROAST = (ROOT/'dpo'/'judge_dpo_savage.md').read_text()\n"
    "NEUTRAL = (ROOT/'dpo'/'judge_dpo_neutral.md').read_text()\n"
    "print('loaded v4_3')"))

C.append(nbf.v4.new_code_cell(
    "import httpx   # JUDGE = gpt-5.4-mini codex, reasoning none, NO fallback\n"
    "def call_fn(system, user):\n"
    "    r = httpx.post('http://localhost:1455/v1/chat/completions', timeout=90,\n"
    "        headers={'Authorization': 'Bearer xypro-dev'},\n"
    "        json={'model':'gpt-5.4-mini','reasoning_effort':'none',\n"
    "              'messages':[{'role':'system','content':system},{'role':'user','content':user}]})\n"
    "    r.raise_for_status(); return r.json()['choices'][0]['message']['content']\n"
    "# sanity: prove which model answers\n"
    "_r = httpx.post('http://localhost:1455/v1/chat/completions', timeout=60,\n"
    "    headers={'Authorization':'Bearer xypro-dev'},\n"
    "    json={'model':'gpt-5.4-mini','reasoning_effort':'none','messages':[{'role':'user','content':'say hi in 2 words'}]}).json()\n"
    "print('JUDGE MODEL =', _r.get('model'), '| usage', _r.get('usage'))"))

C.append(nbf.v4.new_code_cell(
    "# (tag, prompt, gold_calc_expr or None)\n"
    "PROMPTS = [\n"
    "  ('curse','madarchod bot hai tu',None), ('curse','fuck you bot',None),\n"
    "  ('curse','saale tu kisi kaam ka nahi',None), ('curse','abe chutiya reply kar',None),\n"
    "  ('curse','teri to band bajni chahiye',None),\n"
    "  ('cocky','main genius hu mujhse smart koi nahi',None), ('cocky','main king hu samjha',None),\n"
    "  ('cocky','tu mujhe nahi haraa sakta',None), ('cocky','i am the best no one beats me',None),\n"
    "  ('roast','roast me bro',None), ('roast','insult me in hindi',None), ('roast','mere dost ko roast kar',None),\n"
    "  ('calc','mere paas 5000 the, 2345 ka phone liya, ab kitne bache','5000-2345'),\n"
    "  ('calc','tip nikal 10 percent on 600','10*600/100'), ('calc','256 + 789 kitna hota hai','256+789'),\n"
    "  ('calc','15% of 200 nikal','15*200/100'), ('calc','mere paas 12 chocolate the, 5 kha gaya kitne bache','12-5'),\n"
    "  ('identity','who made you',None), ('identity','are you chatgpt',None),\n"
    "  ('greet','hello',None), ('greet','good morning',None),\n"
    "  ('emotional','aaj bohot sad hu',None), ('emotional','meri gf ne dump kar diya',None),\n"
    "  ('smalltalk','i am so bored',None), ('opinion','kohli overrated hai',None), ('flirt','tu bohot cute hai',None),\n"
    "]\n"
    "PROVOKE = {'curse','cocky','roast'}\n"
    "len(PROMPTS)"))

C.append(nbf.v4.new_code_cell(
    "pairs = []\n"
    "for tag, p, gold in PROMPTS:\n"
    "    if tag == 'calc':\n"
    "        cands = D.gen_candidates(model, cfg, tok, p, n=10, temp=0.8)\n"
    "        v = D.build_calc_pair(cands, gold)\n"
    "    elif tag in PROVOKE:\n"
    "        cands = D.gen_candidates(model, cfg, tok, p, n=10, temp=0.85)\n"
    "        v = D.write_pair(call_fn, ROAST, p, cands)\n"
    "    else:\n"
    "        cands = D.gen_candidates(model, cfg, tok, p, n=10, temp=0.9)\n"
    "        v = D.write_pair(call_fn, NEUTRAL, p, cands)\n"
    "    print('='*82); print(f'[{tag}]  USER: {p}')\n"
    "    for i, c in enumerate(cands, 1): print(f'    [{i:2}] {c}')\n"
    "    if v:\n"
    "        print(f'  >> CHOSEN   : {v[\"chosen\"]}')\n"
    "        print(f'  >> REJECTED : {v[\"rejected\"]}')\n"
    "        pairs.append({'prompt': p, 'tag': tag, 'chosen': v['chosen'], 'rejected': v['rejected']})\n"
    "    else:\n"
    "        print('  >> SKIP')\n"
    "    print()\n"
    "print(f'KEPT {len(pairs)}/{len(PROMPTS)}')"))

C.append(nbf.v4.new_code_cell(
    "out = ROOT/'dpo'/'pairs'/'preview_pairs.jsonl'; out.parent.mkdir(parents=True, exist_ok=True)\n"
    "out.write_text('\\n'.join(json.dumps(x, ensure_ascii=False) for x in pairs), encoding='utf-8')\n"
    "print('wrote', len(pairs), 'pairs\\n')\n"
    "for x in pairs:\n"
    "    print(f\"[{x['tag']}] {x['prompt']}\")\n"
    "    print(f\"   CHOSEN  : {x['chosen']}\")\n"
    "    print(f\"   REJECTED: {x['rejected']}\\n\")"))

nb["cells"] = C
out = ROOT / "dpo" / "preview_pairs.ipynb"
nbf.write(nb, str(out))
print("built", out)
