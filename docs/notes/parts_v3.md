# parts v3 - a describer (Qwen2.5-VL) for the plan's words, Qwen-Image-Edit as a second drawer - running notes

Earlier stages: work\parts_pipeline\NOTES.md, work\parts_v2\NOTES.md (not repeated here).
Backups of the code as found: work\parts_v3\parts_gen_before_v3.py.bak, klein_before_v3.py.bak.
Scripts: scripts\dev_parts_v3_*.py. New module: kk2vrc\qwen.py.

## 0. Start (2026-12-20)
- Nothing listened on 8188 -> ComfyUI started by me: pid 20108 (work\parts_v3\comfyui.pid), log work\parts_v3\comfyui.log / comfyui.err.log.
  TO BE STOPPED AT THE END (only that pid).
- ComfyUI 0.18.1, torch 2.6.0+cu124, RTX 3080 Ti 12 GB (2.0 GB in use by the desktop before anything was loaded), RAM 64 GB (43 GB free).

## 1. TextGenerate with the Qwen2.5-VL encoder: does NOT work in stock ComfyUI 0.18.1 (source + one run)
Graph tried through the API: CLIPLoader(clip_name qwen_2.5_vl_7b_fp8_scaled.safetensors, type "qwen_image") -> TextGenerate(clip, prompt,
image = ETN_LoadImageBase64, max_length 64, sampling_mode "off") -> PreviewAny. Result after 42 s (the 9.4 GB file loads):
  AttributeError: 'Qwen25_7BVLI_Config' object has no attribute 'stop_tokens'   (comfy\text_encoders\llama.py, BaseGenerate.generate)
Three separate faults, all in ComfyUI's own code (not mine to edit):
 1. comfy\text_encoders\llama.py Qwen25_7BVLI_Config has no `stop_tokens` (the Qwen3 configs have [151643, 151645]) -> the error above.
 2. nodes_textgen.TextGenerate calls clip.tokenize(prompt, image=image, ...) but comfy\text_encoders\qwen_image.py QwenImageTokenizer
    takes `images=[...]` (a list); `image=` falls into **kwargs and is dropped -> the picture never reaches the model (it is the Gemma
    tokenizer of lt.py that takes `image=`).
 3. The config says lm_head False and BaseGenerate.logits then uses model.embed_tokens.weight as the output matrix. In this file
    lm_head.weight and model.embed_tokens.weight are different tensors (both BF16 152064x3584, mean abs difference 0.016 against a mean abs
    value of 0.009: not tied), and lm_head.weight is not loaded at all -> the words would be nonsense even with 1 and 2 repaired.
 4. (found reading on) BaseGenerate.generate calls self.model.forward directly, so the picture's 3-axis positions (M-RoPE) that
    Qwen25_7BVLI.forward builds from embeds_info are not used while generating.
-> Way taken: kk2vrc\qwen.py starts a small worker process that imports ComfyUI's own code (comfy.sd.load_clip with CLIPType.QWEN_IMAGE,
   its tokenizer, vision tower, transformer and KV cache) and does the four things right from outside: images=[...], stop tokens
   151645/151643, lm_head.weight read from the same file, positions as Qwen25_7BVLI.forward computes them. Nothing in ComfyUI is edited and
   no custom node is needed; the running ComfyUI is asked to unload its models first (POST /free), the worker exits when done.

## 2. The describer worker (kk2vrc\qwen.py) - measured
- Worker = `python -m kk2vrc.qwen --worker <ComfyUI folder> <model file>`, JSON lines on stdin/stdout; class qwen.Describer (start/ask/close).
  Chat form: <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>QUESTION<|im_end|>\n<|im_start|>assistant\n
  (starts with <|im_start|>, so ComfyUI's tokenizer adds no template of its own). Greedy decoding, stops at 151645/151643.
- Load: 13-18 s with the file in the disk cache (the first load through ComfyUI took 42 s cold). 7.9 GB on the card, peak 8.3 GB.
  Answers: about 5 words (tokens) a second - the fp8 weights are cast for every token - so 1.5 s for one word, 5-10 s for a sentence;
  the picture itself (750-1300 tokens for about 1000 px) costs 0.4-0.9 s.
- First version asked ComfyUI's loader before every question (clip.load_model(tokens)) and kept the output layer on the card: with
  1.2 GB free the loader moved weights out and in, one answer took 82 s and the peak was 15 GB (spilling into shared memory).
  Now: loaded once, output layer (lm_head, 2.2 GB float32) in main memory -> 2 GB of the card stay free, every answer 1.5-12 s.
- Next to klein: both cannot be on the card. Describer.start() posts /free to the running ComfyUI (its models go; klein loads again with
  its next job, about 10-20 s), the worker exits after the plan is written.
- Sanity (scripts\dev_parts_v3_sanity.py; pictures describe_exp\_sanity_*.png): 4 lines of drawn text read back without a fault, 5 of 5
  shapes with colour and place, "purple star?" -> "No.", right-of / below right, count right. So the picture reaches the model properly.

## 3. Ways of asking, round 1 (scripts\dev_parts_v3_describe_exp.py, answers in describe_exp\<set>_<name>.jsonl, log describe_exp_run1.log)
Close-ups = bands of the figure's box (upper 8-55 %, neck 10-38 %, middle 30-75 %, legs 45-100 %, feet 72-100 %), pictures describe_exp\_look_*.jpg.
- "open" (whole picture, one list): sample_c 5 crude lines (jacket "blue, long sleeves, cuffs", "grey thigh-high stockings" right, no collar,
  no neckerchief); Sample A: the answer ran into a loop ("Black; Fishnet stockings" 30 times, 55 s); Sample B: best (choker with buckle, red bow,
  belt with buckle, white trim on the skirt) but "arm bands red and white braided" = her braids.
- "part" question "Describe only the X in one line: colours, how far it reaches, material, trims and details" (whole and close-up):
  the model fills every slot it is offered -> INVENTED in nearly every answer ("reaching just above the knees", "shiny material", "small bow
  at the end", gloves "up to the elbows" on sample_c). Close-ups are better than the whole picture (Sample B shirt close-up: "white, sleeveless,
  cropped shirt with a red bow tie and a blue and white striped ribbon tied around the waist"; boots: "white knee-high boots with brown
  trims and a pink diamond-shaped detail").
- yes/no probes ("Is there a choker ...? Answer yes or no"): 15 of 15 "Yes" (true for about 8). Useless in that form.
- left/right in one question ("same: yes or no / leg on the left of the picture: ... / leg on the right ..."): "same: no" followed by two
  identical lines (sample_c, Sample A arms, Sample B arms); Sample A legs "same: yes"; thigh strap "rope / rope" for Sample B (true: one). 0 of 6 usable.
- one-word forced choice: gloves "wrist" on sample_c (right), but "wrist" for Sample B and "forearm" for Sample A, who wear none.

## 4. Round 2 (scripts\dev_parts_v3_describe_exp2.py, describe_exp\r2_<set>_<name>.jsonl, log describe_exp_run2.log). Figure put on white.
- "phrase" ("Write one short phrase ... like a label in a shop: main colour, kind, then only the features you can clearly see (collar, cuffs,
  trims, pattern, see-through parts, buckle or clasp)"): the model ECHOES the list in the brackets: "Teal neckerchief, collar, cuffs, trims,
  pattern, see-through parts, buckle, white". 0 of 19 usable. Whatever feature the question names comes back as a feature of the garment.
- "draft" ("A tagging program described X as "<tagger words>" ... write the corrected description ... add the colours of collar, cuffs,
  trims and clasps"): keeps the tagger's words and appends collars, cuffs and clasps to everything ("Black high-leg leotard with blue collar,
  cuffs, and trims, gold clasps"; "socks with black collars"). 2 of 19 better than the tagger (sample_c jacket "white sailor collar" - but
  "blue cuffs, gold clasps"; Sample B boots "brown and pink accents"). Not usable.
- "letters" (choices by letter with a "none" among them): 9 of 12 right. Neck: sample_c "B neckerchief + D ribbon bow" (the bow is the knot),
  Sample A "A scarf", Sample B "C choker band + D ribbon bow" (both right). Waist: Sample A "B sash tied in a bow", Sample B "A belt with a buckle" right,
  sample_c "B sash" WRONG (the neckerchief's ends). Gloves: sample_c "B wrist" right, Sample B "A none" right, Sample A "B" wrong (no gloves; sleeves).
  Sleeve ends: sample_c "C cuffs of another colour" right, Sample A C (black cuffs: acceptable), Sample B "D frills" wrong (no sleeves).
- one limb per close-up (legs split at the gap between them, arms at the body's middle): the split itself failed on Sample A (legs overlap ->
  the gap found was between leg and dress panel) and sample_c (legs crossed: no gap); on Sample B the leg with the rope gave "rope", the other
  leg "strap" (nothing there). Arms: Sample B's bandaged arm "bare skin". 0 of 4 limbs read right. Dropped.
- Lesson: this 7B model answers to the form of the question. It must not be offered slots or lists to fill; a choice by letter with a
  "nothing" among the choices is the only form that got "no" out of it.

## 5. Truth table (written by me from the illustrations; left/right = the wearer's, picture left = her right)
sample_c: n1 jacket blue cropped long-sleeved | n2 large WHITE sailor collar | n3 WHITE turned-up cuffs | n4 neckerchief teal green |
  n5 gold star clasp | n6 black high-leg leotard | n7 gloves black, end at the WRIST | n8 frills = WHITE frilled rings round the upper thighs |
  n9 stockings GREY, sheer (not black) | n10 thigh-high | n11 garter straps | n12 both legs alike | n13 boots blue(-grey), ankle, heeled |
  n14 boots: folded cuff + buckled strap
Sample A: t1 scarf dark/black, long | t2 teal lining | t3 very long ends fading to purple | t4 blue sleeveless short kimono dress, flower print |
  t5 obi sash (striped black-and-white, bow) | t6 see-through black chest panel / white frilled neckline | t7 hem panels with pink lining |
  t8 black see-through detached sleeves | t9 legwear differs between the legs | t10 thigh-high on her LEFT leg | t11 knee sock on her RIGHT leg |
  t12 crossed straps on her RIGHT thigh | t13 shoes dark with white soles (not plain white)
Sample B: s1 black choker | s2 with a buckle | s3 red (striped) ribbon bow at the NECK, a part of its own | s4 white sleeveless cropped shirt |
  s5 fishnet chest panel | s6 blue striped sash tied in a bow under the bust | s7 red pleated mini skirt | s8 white lace hem | s9 white belt with
  buckle | s10 suspenders | s11 white bandage on the upper arm | s12 on her RIGHT arm only | s13 red-and-white rope with tassels on the thigh |
  s14 on her RIGHT thigh only | s15 socks NAVY and short (end under the knee, just above the boots) | s16 boots white with brown/pink diamond trim
Tagger-only plan (work\parts_pipeline\final\<name>\parts_plan.auto.json) against it:
  sample_c: right n1 n4 n6 n10 n11 n12 n13 (7); wrong n9 (black), n7 ("half gloves" = fingerless) (2); missing n2 (collar has no colour) n3 n5 n8 n14 (5). 7/14
  Sample A: right t1(black; not "long") t4 t5(obi, not striped) t8 t9 (5); wrong t13 ("white shoes") (1); missing t2 t3 t6 t7 t10 t11 t12 (7). 5/13
  Sample B: right s1 s4 s5 s7 s9 s10 s13 (7) + s11 half (bandages, no colour, no place); wrong s15 ("black knee-high") (1);
         missing s2 s3 s6 s8 s12 s14 s16 (7). 7.5/16
  Total tagger: 19.5 of 43 right, 4 wrong, 19 missing, invented 1 (Sample B "arm guards", already switched off by the plan's own rule).

## 6. Rounds 3 and 4 (scripts\dev_parts_v3_describe_exp3.py / _exp4.py; describe_exp\r3_<name>.jsonl, r4_<name>.jsonl; logs describe_exp_run3.log, _run4.log)
- One colour word ("What colour is the X of this character? Answer with one or two colour words only."): right 12 of 19 against my eye
  (sample_c neckerchief Green, jacket Blue, gloves Black, boots Blue; collar White, cuffs White; Sample B shirt White, skirt Red, bandages White,
  strap "Red and white", boots White ...). Wrong where a neighbour is in the close-up: Sample B "collar" (the choker) Red = the ribbon beside it,
  Sample A dress Purple (the pink hem panels), Sample A sleeves Blue, sample_c stockings Brown (grey-brown sheer; the tagger said black).
  Asked about a collar or cuffs that do not exist (Sample B's sleeveless shirt) it still names a colour ("Red", "Red") -> such questions only
  where the tagger already named the thing.
- One plain sentence, the answer's first words given ("...<|im_start|>assistant\nThe boots" - prefill): good where the close-up shows only
  that garment: boots 3 of 3 ("The boots are dark blue with a gold buckle and a strap." / "white with brown accents and a pink diamond design." /
  Sample A "white with black accents and appear to be sneakers"), Sample B skirt ("short, pleated red skirt with a white lace trim"), Sample B rope
  ("red and white with a tassel hanging from it"), Sample B choker ("black with a silver buckle and a red bow" - the bow is the neck ribbon).
  Bad elsewhere: sample_c gloves "black with teal accents and a bow detail", stockings "dark brown with a light blue top and a gold buckle
  detail", Sample A scarf "blue with a black and white striped pattern", Sample B bandages "wrapped around the forearms". 6 good of 18, 8 would
  put wrong things into the words. -> built in for footwear only.
- Choice by letter asked in THREE orders of the choices, counted only when all three agree (round 4):
  * side of a part ("Look at the X. Where is it worn? A: on both thighs / B: only on the thigh at the left side of the picture / C: only ... right"),
    on the close-up: 11 part questions -> 1 unanimous side: Sample B's rope "left of the picture" x3 = her RIGHT thigh (right). No wrong side
    (sample_c frills came close: left, left, right). Sample B's bandage: "both" x3 (wrong, but that is the tagger's state). On the WHOLE picture
    everything is "both". With two orders only, sample_c's frills would have been given a side wrongly (position B twice).
  * "Compare the socks or stockings on the two legs" (same / longer left / longer right): never unanimous, on any character -> Sample A's
    two different legs are NOT found. Not built.
  * gloves length sample_c: wrist x3 (right). Legwear length: sample_c thigh x3, Sample A thigh x3 (the longer one), Sample B knee x3 (right: just under the knee).
  * sheer / opaque / fishnet: sample_c sheer, opaque, opaque (missed), Sample A fishnet x3, Sample B sheer, opaque, opaque (rightly not unanimous).
  * sleeve ends: sample_c cuffs x3 (right), Sample A cuffs x3 (her detached sleeves do end in cuffs), Sample B "frills" x3 (WRONG: no sleeves) -> only
    asked when the tagger's words have long sleeves.
  * sash under the bust: never unanimous (Sample B's blue sash bow not found, sample_c's wrong "bow" not unanimous either). Not built.
  * choker / ribbon bow at the neck as yes/no in two orders: Sample A "yes, yes" to both (WRONG twice), Sample B yes/yes (right), sample_c ribbon yes
    (the neckerchief's knot). The many-letters form of round 2 was better (Sample A "A: scarf" only) -> built: letters of all that are there, two
    orders, and a ribbon is only added when the plan has no scarf / neckerchief / tie at the neck.

## 7. Built: parts_gen.describe (section 1b of parts_gen.py) - what make_plan now does
- make_plan(illustration, folder, settings, log, describe_it=None): tagger plan -> written -> copy parts_plan.tagger.json -> describe() ->
  written again + parts_describe.json (every question and answer). Runs for a NEW plan unless describe_it False or settings
  sheet_generator "describe": false; for an existing plan only when its top-level "describe" is true and it has no "described" record.
  Model missing or any error: the tagger's plan stays (log line). Top-level keys written: "describe": true/false, "described": {model, seconds,
  load_seconds, questions, changed}. Per part: "words_tagger" (new key, in PLAN_KEYS after "words"), notes starting with "설명 모델:".
- Questions (exact texts in parts_gen.describe), per built part, close-up by kind:
  1. "What colour is the X of this character? Answer with one or two colour words only." -> put before the words when the tagger had no
     colour; for legwear / gloves-kind / footwear a colour that differs from the tagger's sets "colour": "auto" (looked up in the illustration).
  2. words have "sailor collar" without a colour (top/dress/bodysuit): "What colour is the sailor collar of the X?" -> "<colour> sailor collar".
  3. words have long sleeves and no cuffs: "What are the ends of the sleeves of the X like?" A no sleeves / B plain / C cuffs of another colour /
     D frills, three orders, all agreeing on cuffs -> "What colour are the cuffs ...?" -> "... and <colour> cuffs".
  4. gloves (the word "glove" in the words): "How far up the arm do the gloves reach?" none / wrist / half of the forearm / elbow / above the elbow,
     three orders -> "length" + the adjective in the words; "none" x3 -> check: true + note.
  5. legwear that is not "mismatched": "How high do the X reach at their longest?" ankle / middle of the calf / just under the knee / over the knee,
     three orders -> ankle, calf, knee set "length" (thigh: nothing to cut); "What are the X like?" opaque / thin see-through / fishnet -> word added.
  6. footwear: "Describe the X of this character in one short sentence. Only what is clearly visible in the picture." with the answer begun
     "The X" -> what follows "with" is appended (cut at "and appear/seem...", at most 12 words, nothing about socks or legs).
  7. accessory / frill / other / gloves-kind on an arm or leg: "Look at the X. Where is it worn?" both / only left of the picture / only right of
     the picture, three orders on the close-up, all agreeing -> "side" (picture left = her right). Never for legwear and footwear.
  8. neck: "Which of these does the character wear at the neck? Write the letters of all that are clearly there, then stop." scarf / neckerchief /
     choker band / ribbon bow / necktie / none, two orders, what both name: a tagger "collar" + "choker" -> "What is on the choker band?" none / plain /
     buckle / bell or pendant (three orders) -> "<colour> choker with a buckle"; "ribbon bow" and no scarf / neckerchief / tie / ribbon in the plan ->
     its colour asked -> a new part "<colour> ribbon bow at the neck" (neckwear, layer 6, check: true).
- First unattended plans (scripts\dev_parts_v3_run.py plan; log plan_run1.log; work\parts_v3\<name>_auto\parts_plan.json, parts_plan.tagger.json,
  parts_describe.json, plan_check.jpg):
  * sample_c 28 questions, 36 s of asking + 81 s loading (ComfyUI still held the 20 GB edit model: it had to be given back first; 18 s otherwise):
    02 "blue cropped long-sleeved shrug jacket with white sailor collar and white cuffs", 04 "black short wrist-length gloves" + length wrist,
    05 "blue frills at the hips and thighs" (the frills are white with a pale blue shade: not right), 06 colour auto (tagger black, describer brown),
    07 "blue high-heeled ankle boots with a gold buckle and a strap".
  * Sample A 10 questions, 19 s + 18 s: 03 colour auto, 05 "white shoes with a black strap and a small black design on the side" + colour auto.
    Nothing about the scarf's colours, the dress's panels, or which leg has what.
  * Sample B 25 questions, 45 s + 17 s: 01 "black choker with a buckle", 05 "white arm bandages" (side NOT found: "both" x3), 06 side right (right),
    07 length knee, 08 "white knee-high boots with brown accents and a pink diamond-shaped design on the side", 13 NEW "red ribbon bow at the neck".
    Missed: the blue sash bow, the white lace hem, the socks' navy.
- Truth table, describer plan: sample_c right 11 + n9 half (colour auto; words still say black), wrong n8 (frills "blue"), missing n5 -> 11.5/14.
  Sample A right 5 + t13 half -> 5.5/13, missing 7 (t2 t3 t6 t7 t10 t11 t12). Sample B right 12 + s15 half (length right, colour still black) -> 12.5/16,
  missing s6 s8 s12. Total 29.5 of 43 (tagger 19.5; a person 43): wrong 1 + two halves, missing 11, invented 0 (nothing added that is not in the picture;
  one inexact colour). The describer closes 10 of the 23.5 facts between tagger and person (43 %): sample_c 4.5 of 7, Sample B 5 of 8.5, Sample A 0.5 of 8.

## 8. Part 2 - Qwen-Image-Edit 2509 + Lightning 4 steps (scripts\dev_parts_v3_qwen_edit.py, pictures + log.jsonl in work\parts_v3\edit_exp)
- Graph (API): UNETLoader(qwen_image_edit_2509_fp8_e4m3fn.safetensors, weight_dtype default) -> LoraLoaderModelOnly(Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16,
  strength 1.0) -> ModelSamplingAuraFlow(shift 3.0) -> CFGNorm(strength 1.0) -> KSampler(steps 4, cfg 1.0, euler, simple, denoise 1.0);
  CLIPLoader(qwen_2.5_vl_7b_fp8_scaled.safetensors, type "qwen_image") -> TextEncodeQwenImageEditPlus(prompt, image1..3, WITHOUT vae) -> ReferenceLatent per
  picture (VAEEncode with VAELoader(qwen_image_vae.safetensors) of the picture as given: the template at exactly the output size; with the vae given to the
  encode node it would resize every reference to 1 megapixel, multiples of 8) ; negative = ConditioningZeroOut (not evaluated at cfg 1);
  EmptySD3LatentImage(width, height); VAEDecode -> PreviewImage. This is ComfyUI's template image_qwen_image_edit_2509 ("raw latent" variant, LoRA switch on).
- Smoke (sample_c turnaround, klein's TURN_TEXT, keyed template + illustration; edit_smoke.log):
  1344x768 (1.03 MP): first picture 207 s (the 20 GB file loads: 8.4 GB on the card, 11 GB offloaded to RAM), second seed 24 s;
  1808x1024 (1.85 MP, klein's size): 49.5 s and 41.6 s. Mannequin shift front/side/back 0/0/0, 0/0/0, 1/5/1, 0/1/0 px. No out-of-memory.
  Seen: front view close to the illustration (periwinkle jacket, white sailor collar, white cuffs, WRIST gloves, star clasp, grey stockings with
  garter straps in seed 1), but the SIDE mannequin was left bare in 2 of 2 at 768 and the back view lacks the leotard; skin-pink thighs (seed 1).
- Cases (scripts\dev_parts_v3_qwen_edit.py cases; logs edit_cases_qwen.log, edit_cases_klein.log, edit_exp\log.jsonl with every text; contact sheets
  edit_exp\_<case>.jpg and _<case>_cut.jpg, rows labelled case / wording / drawer / seed). All at 1808x1024, corrected v2 plans as the words,
  references as klein gets them (turnaround: keyed template + illustration; part: keyed template + illustration + v2 turnaround). "same" = klein's
  TURN_TEXT / PART_TEXT; "own" = a wording written for Qwen (picture-side wording for the legs; "cover only the hands and end at the wrists"; etc.).
  Shift = parts_gen.check front / side / back px; the pipeline judges front and back (limit 4), the side is redrawn by tidy anyway.
  * sample_a_legs (turnaround; truth: thigh-high on her LEFT, knee sock + crossed straps on her RIGHT):
    qwen same s1 front RIGHT (all three facts), back wrong (two knee socks); shift 0/3/2. qwen same s2 front RIGHT, back RIGHT, but one sleeve missing; 1/12/1.
    qwen own s1 both thigh-high (wrong) 0/3/1; own s2 both thigh-high and it drew her HAIR AND FACE on the side and back mannequins 1/2/0.
    klein same s1, s2: both legs thigh-high (0 of 2), shift 1/1/1 both.
    -> legs different and on the right side: qwen 2 of 2 with klein's wording, 0 of 2 with the explicit left/right wording (it copies the
       illustration; told in words it does worse); klein 0 of 2 (0 of 4 before). Scarf in the turnaround: teal lining + purple ends qwen 4 of 4, klein 0 of 2 teal.
    BUT qwen paints SKIN where the outfit leaves the body bare (shoulders, chest, thighs: 4 of 4 pictures; cloth share 1.2-2.0 of the body) although the
    text says the body stays the key colour ("Bare parts of the body stay ..., never skin-coloured" in the own wording: still skin 2 of 2).
    The skin survives klein.cut_keyed (edit_exp\sample_a_legs_same_qwen_s1_cut.png).
  * sample_c turnaround (smoke, klein's wording, 2 seeds x 2 sizes): 0 of 4 complete - side view left bare 3 of 4, leotard missing 2 of 4 (once replaced by
    briefs + garter belt), stockings missing 1 of 4. Wrist gloves, white collar, white cuffs right in the front view 3 of 4.
  * sample_b_turn (turnaround): klein s1, s2: rope on her right thigh only 2 of 2, bandage on BOTH arms 2 of 2 (wrong), shift 2/8/3 and 1/11/3.
    qwen s1: side view bare, a flag-coloured arm guard instead of the bandage, invented straps on the back; 1/3/4.
  * sample_c_gloves (part): klein same 2 of 2 forearm-length (too long); qwen same 0 of 2 (elbow-length), own 1 of 2 wrist-length but that one has no glove
    in the side view. Shift qwen 3/3/3, 1/1/1, 3/3/3; klein 4/6/2, 1/5/2.
  * sample_b_bandage, sample_b_rope (parts): qwen 0 of 8 usable - it does not draw "only this part": the whole outfit appears on one or two of the mannequins
    (8 of 8), a front view turned into a back view (2 of 8), and front/back shift 3-12 px (8 of 8 over the limit; check ok False 8 of 8).
    klein same: bandage on both arms 2 of 2 (wrong side), rope s1 on both thighs, s2 on her right thigh but with the skirt drawn too; front/back shift 0-2 px.
  * sample_a_scarf (part): qwen purple ends 4 of 4, teal lining 1 of 4 (and then the whole scarf teal), stockings drawn too 1 of 4, front/back shift
    8/7, 1/6, 8/8, 3/7 (0 of 4 within 4 px). klein: black scarf with purple-to-pink ends, no teal, 2 of 2, shift 1/2, 1/1.
- Seconds per picture, 1808x1024, 4 steps: qwen 41-49 s (turnaround, 2 references), 65-73 s (part, 3 references); klein 17-35 s. The first picture after
  the other model was in memory: qwen 179 s and 207 s, klein 182 s - every switch between klein and Qwen-Image-Edit costs about 3 minutes
  (20 GB read again; 8.4 GB on the card, 11-13 GB offloaded). (Two later figures, 307 s and 481 s, were measured while two of my own runs queued
  klein and Qwen jobs alternately by mistake - not a fair number, only a warning what mixing the two drawers per picture would cost.)
- VERDICT (c): NOT built in. As the drawer of PARTS Qwen-Image-Edit is clearly worse than klein: not registered (12 of 12 Sample B/Sample A part pictures over
  4 px front/back) and it does not keep to one part. As the drawer of the TURNAROUND it copies the illustration more faithfully where it works (Sample A: the
  two different legs 2 of 2, scarf colours 4 of 4, dress print) and stays registered front/back (7 of 7 within 4 px), but it paints skin on the mannequin
  (cannot be told off by words), leaves views bare or drops garments (sample_c 0 of 4 complete, Sample B 0 of 1), once drew hair and face. klein's turnaround is
  complete and keyed 6 of 6. So no "drawer" key in settings or plan. The experiment script stays as the record.
  What would be worth a later look (not done): Qwen's Sample A front view as an extra REFERENCE picture for klein's legwear part.
  * sample_b_turn qwen s2 (drawn later): front view bandage on her right arm only and rope on her right thigh only (both RIGHT; klein has the bandage on both),
    but the side view is bare again (2 of 2), the back view has the bandage on the wrong arm, and the hair bow was put at the neck; shift 1/3/1.
    So: one-sided things in the FRONT view of a turnaround - qwen 4 of 4 pictures with klein's wording (Sample A 2, Sample B 2), klein 0 of 4 legs / 0 of 2 bandage /
    2 of 2 rope; complete and keyed turnarounds - qwen 0 of 8, klein 6 of 6.

## 9. Describer rules tightened after the first plans, and the unattended runs (Part 1e)
- Two changes to parts_gen.describe after plan_run1 (those first plans are kept in work\parts_v3\plan_run1\<name>):
  * a colour is put in front of colourless tagger words only when the close-up AND the whole picture give the same colour word (an open answer cannot be
    asked in several orders). sample_c's frills still come out "blue" (both pictures say blue: it names the pale blue shading; truth white with blue edges).
  * "colour": "auto" on disagreement is not set when the words say see-through / fishnet / sheer / mesh / lace (Sample A's black see-through sleeves were
    called "blue": through thin cloth the model names what lies behind).
- Run: python scripts\dev_parts_v3_run.py run sample_c sample_a sample_b  -> work\parts_v3\<name>_auto (log auto_run.log). No Unity build (out=None).
- Final plans of the unattended run (work\parts_v3\<name>_auto\parts_plan.json; questions and answers in parts_describe.json beside it):
  * sample_c (29 questions; describer 119 s of which 81 s loading - the 20 GB edit model had been in ComfyUI before; 17 s when klein was):
    02 "... with white sailor collar and white cuffs", 04 "black short wrist-length gloves" + length wrist, 05 "blue frills ..." (wrong colour),
    06 colour auto, 07 "... with a gold buckle and a strap". Neck question named "neckerchief" and "ribbon bow": nothing added (the plan has a neckerchief).
    The frills nearly got a side (answers left, left, right in the three orders) - the third order saved it.
  * Sample A (10 questions, 35 s): only 05 "white shoes with a black strap and a small black design on the side" + colour auto. Scarf colour answer "Blue",
    dress "Purple", sleeves "Blue" - none used (not AUTO_KINDS, or see-through).
  * Sample B (29 questions, about 62 s): 01 "black choker with a buckle", 06 side right, 07 length knee, 08 "white knee-high boots with brown accents and a pink
    diamond-shaped design on the side", 13 NEW "red ribbon bow at the neck". The bandages keep the tagger's "arm bandages": close-up "White", whole
    picture "Red and white" -> not agreed, no colour (plan_run1 had "white arm bandages" by the looser rule). Bandage side: A, C, B = both, both, both.
- CORRECTION of my truth table, t13: looked at Sample A's feet again (describe_exp\_sample_a_feet.png): the SHOES are white / pale sandals with pale straps;
  the dark thing is the sock inside. So the tagger's "white shoes" is right, the person's "black split-toe shoes with thick white soles" (v2) reads the
  sock as the shoe, and the describer's added "with a black strap and a small black design on the side" is a detail that is NOT there (straps are pale).
  Footwear sentences: 2 of 3 right (sample_c, Sample B), 1 of 3 with an invented detail (Sample A).
- Truth table, final describer plans (strict; a half = partly right):
  sample_c: right n1 n2 n3 n4 n6 n7 n10 n11 n12 n13 (10) + half n9 (colour auto gives a dark brown-grey, not sheer) + half n14 (buckle and strap, no folded cuff);
          wrong n8 ("blue frills at the hips and thighs"); missing n5. 11/14 (tagger 7)
  Sample A:  right t1 t4 t5 t8 t9 t13 (6); missing t2 t3 t6 t7 t10 t11 t12 (7); invented 1 (the shoes' black strap). 6/13 (tagger 6 with t13 corrected)
  Sample B:  right s1 s2 s3 s4 s5 s7 s9 s10 s13 s14 s16 (11) + half s11 + half s15 (length right, still "black"); missing s6 s8 s12. 12/16 (tagger 7.5)
  TOTAL describer 29 of 43 right, 1 wrong, 11 missing (+ 4 halves), invented 1.   Tagger 20.5 of 43 right, 3 wrong, 19 missing, invented 1.
  A person: 43 by definition. The describer closes 8.5 of the 22.5 facts between tagger and person = 38 % (sample_c 4 of 7, Sample B 4.5 of 8.5, Sample A 0 of 7).

## 10. Three ways by eye (tagger-only = work\parts_pipeline\<name>\parts_overview.jpg, hand-corrected = work\parts_v2\<name>\parts_overview.jpg,
##     describer auto = work\parts_v3\<name>_auto\parts_overview.jpg; all looked at beside the illustration)
- Run times of the unattended run (tagger + describer + klein, no Unity): sample_c 16.4 min, Sample A 13.1 min, Sample B 18.8 min (auto_run.log).
- sample_c. Differences a person's words made (v2 against tagger-only): white sailor collar, wide white turned-up cuffs, wrist gloves, sheer grey stockings,
  white frilled rings on the thighs, teal neckerchief with star clasp, periwinkle instead of royal blue, halter leotard, boots with folded cuff.
  Describer auto has: white collar (front; back still blue with a white line), white cuffs (narrow, not turned-up), gloves cut at the wrist,
  stockings dark brown-grey by colour auto (not sheer) = 3.5 of 9. Not: frills (still blue blobs at the hips), neckerchief green without star, royal blue,
  leotard, boots. The turnaround still draws long gloves (only the part is cut by "length").
- Sample A. A person's words gave: scarf with purple ends and teal lining, one thigh-high (her left) + one knee sock (her right) + thigh straps as parts of
  their own, dark shoes, dress with striped obi and frilled neckline. Describer auto: none of it - black scarf, two fishnet thigh-highs, white shoes; the
  picture is the tagger-only picture again (0 of 6). The describer asked 10 questions and changed the shoes' words only (and those wrongly).
- Sample B. A person's words gave: choker with buckle, red neck ribbon as a part, blue striped sash bow, rope on her right thigh only, bandage on her right
  upper arm only, short navy socks, boots with brown/pink diamond trim. Describer auto has: choker with buckle, the red neck ribbon (added part 13, drawn
  in all three views), rope on her right thigh only (side: right), boots with brown top and pink diamonds, socks cut at the knee but black and too high
  = 4.5 of 7. Not: bandages on both arms, no blue sash (a white bow), socks' colour.
- Plainly: the describer closes about 8 of 22 of the visible differences (a good third; truth table 8.5 of 22.5 = 38 %), all of it on the two outfits
  whose corrections are of the kind "what colour / how long / is there a second thing at the neck / on one side" - and nothing where the correction is a
  left/right difference of a pair, a two-coloured garment, or a part the tagger has no word for. The tool is still not unattended for Sample A-like outfits.

## 11. End state
- kk2vrc\parts_gen.py: section 1b added (describe, close_ups, _colour_answer, _colours_in, _described, DESCRIBE_FILE, AUTO_KINDS, SIDE_KINDS_ASKED),
  make_plan(..., describe_it=None), PLAN_KEYS has "words_tagger", PLAN_HELP two more sentences, module docstring. Before: work\parts_v3\parts_gen_before_v3.py.bak.
- kk2vrc\qwen.py new (worker + Describer). kk2vrc\klein.py NOT changed (identical to klein_before_v3.py.bak).
- scripts: dev_parts_v3_ask.py, _sanity.py, _describe_exp.py .. _exp4.py (experiments), _qwen_edit.py (Part 2), _run.py (unattended run), _test.py
  (15 checks of the describer's safety rules with a stand-in model, no GPU: all pass).
- Real model, final code: sample_c's plan described three times (plan_run1, the unattended run, a re-check on an existing plan with "describe": true) -
  the same answers each time (greedy decoding); 29 questions in 38 s + 17 s loading.
- ComfyUI (pid 20108, started by me) stopped at the end; nothing listens on 8188; no worker process left. Unity was never touched.
