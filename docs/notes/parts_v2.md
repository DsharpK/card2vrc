# parts v2 - side / length / colour keys, sheet path placed by a turnaround - running notes

Earlier stages: work\parts_pipeline\NOTES.md (not repeated here). Code: kk2vrc\parts_gen.py section 7 (+ klein.py colour helpers).
Backups before this stage: work\parts_v2\parts_gen_before_v2.py.bak, klein_before_v2.py.bak.
Scripts: scripts\dev_parts_v2_run.py (plans / run / fit), scripts\dev_parts_v2_body.py (limb map picture).

## 0. Start (2026-12-20)
- ComfyUI was not running -> started by me: pid 45040 (work\parts_v2\comfyui.pid), log work\parts_v2\comfyui.log. To be stopped at the end.
- Read: NOTES of the pipeline, parts_gen.py, klein.py, dev_parts_gen_fix.py, README section, the four final overviews and the illustrations.
- By eye from the illustrations (left/right = the WEARER's; picture right = her left):
  * Sample A: thigh-high stocking with fishnet top on her LEFT leg; knee sock with fishnet top + two crossed black straps on her RIGHT leg.
  * Sample B: rope with tassels on her RIGHT thigh only; bandage on her RIGHT upper arm (shoulder to elbow; the other arm is behind her, shoulder bare);
    navy socks end a little under the knee, above the boots.
  * sample_c: gloves end at the wrist; stockings are translucent grey, not black.

## 1. Where limbs and joints come from (body_map)
- The avatar profile gives both exactly: sheet.Body renders the body with fit.SEGMENTS per triangle -> a label per pixel
  (torso / left arm / right arm / left leg / right leg), and the humanoid bones (upper_arm, lower_arm, hand, upper_leg, lower_leg, foot),
  posed with the arms 45 degrees down like the template, are projected into each view (raster.Window.to_pixels).
  9.4 s once, then kept in <sheet folder>\template\limbs.npz. Checked against the template's mask (>= 93 % overlap) so a template
  copied from another avatar is noticed.
- Fallback without a profile ("template"): joints at fixed shares of the figure's box, measured on sample_avatar
  (_JOINT_SHARES), pixels given to the nearest limb line. Picture of both: work\parts_v2\_body_map.png, _body_map_fallback.png
  (blue lines = where each "length" cuts). Both look right by eye on this template; only the profile way is exact.
- Lengths as places along the limb (0 shoulder/hip, 1 elbow/knee, 2 wrist/ankle, 3 fingertips/sole):
  glove (kept from the hand): wrist 1.86, forearm 1.5, elbow 1.06, upper arm 0.45;
  sleeve / arm band (words sleeve, upper arm, shoulder, armband: kept from the shoulder): upper arm 0.9, elbow 1.1, forearm 1.5, wrist 2.0;
  sock / boot (kept from the sole): ankle 1.8, calf 1.5, knee 1.1, thigh 0.42. Fixed numbers of mine, not measured from anything.

## 2. Dry test of the keys on the OLD pictures (no drawing): scripts\dev_parts_v2_dry.py
Copies of work\parts_pipeline\final\<name> in work\parts_v2\_dry\<name>, keys of the v2 plan put on the parts the old run has, fit_parts.
- side (Sample B 05 bandage right, 06 rope right): front layer keeps the picture-left limb, back layer the picture-right one, side view kept.
  2 of 2 parts cut on the right limb (work\parts_v2\_dry\sample_b\parts_overview.jpg rows 05, 06). The rope's BACK drawing is a rope round the hips
  (klein's fault, old run): the side cut keeps half of that - cutting cannot repair a wrong drawing.
- length: sample_c gloves "wrist" -> about half of the elbow-long gloves cut away, clean edge across the arm, all three views (1 of 1);
  Sample B bandage "elbow" (kept from the shoulder because the words say "upper arm") -> 50 % cut, ends at the elbow (1 of 1);
  Sample B socks "knee": drawn shorter than the knee -> nothing cut, note "그려진 파츠가 지정한 길이보다 짧습니다" (as the task asks).
- colour: sample_c stockings "auto" -> #3e3d41 to #827e7b (the illustration's translucent grey), garter lines and shading kept (1 of 1 asked).
- overview: first version showed the drawing (on_body.png) in the left column, so a fitted part looked unchanged there. Changed: a part with
  full_<view>.png backups is shown as bare mannequin + fitted layers, marked "맞춤 후".

## 3. "colour": "auto" on EVERY built part of the old runs (20 parts; honest count)
Picture per character: work\parts_v2\_auto_colours_<name>.png (drawn swatch, auto swatch, colours found at the part's heights, part before/after);
work\parts_v2\_auto_colours_truth.png = crops of the illustration beside drawn/auto swatches for the doubtful ones.
Three versions of the picking rule:
 v1 largest of the 8 colour groups at the part's heights whose median shows the colour word: Sample A dress "blue" -> the dark navy of the
    shadows (wrong), Sample B rope "red-and-white" -> all red (wrong), Sample B choker "black" -> dark brown hair (wrong), sample_c boots -> navy (wrong).
 v2 + two-colour words ("red-and-white") left alone, black/white/grey take the least coloured group, others the group nearest to the drawn
    colour when the drawn colour shows the word too: Sample B skirt -> pink-red #dd4e61 (wrong: a small mixed group).
 v3 (kept) the PIXELS at those heights that show the word themselves, three shades among them (>= 20 % each), then the same choice:
    Sample B skirt -> #7e0f35, the dark crimson of her braid ends: still wrong (true about #b0223c, the drawn #a61e3a was better).
By eye against the illustrations, v3:
 - sample_c 7 parts: 01 neckerchief right (muted teal, the drawn one was too vivid), 02 jacket right (dull periwinkle), 03 leotard / 04 gloves
   right (hardly moved), 06 stockings right (grey), 07 boots right; 05 frills doubtful (warm white #fff3ed, the illustration's are cool white).
   6 right, 1 doubtful.
 - Sample A 5 parts: all "black" -> the illustration's navy black (#2a2945): scarf, sleeves, stocking plausible; dress left as it is (dE 7).
   The scarf's teal lining and purple ends are NOT made by this (one colour only). 5 plausible, none a clear gain except the tone.
 - Sample B 8 parts: socks right (dark navy); shirt, bandage, boots unchanged (white); rope left alone with a note (two colours);
   skirt WRONG (too dark and purple), choker WRONG (dark purple-brown of the hair, band of 2 % of the height), ribbon doubtful.
   5 fine (4 of them no change), 2 wrong, 1 doubtful.
 Total: 16 of 20 fine (of which about 9 are a real change for the better or the same tone), 2 doubtful, 2 wrong. The wrong ones are parts whose
 colour name is shared by a larger thing at the same height (red skirt / red braid ends, black choker / dark hair). So "auto" is a per-part
 choice, default "keep"; "#rrggbb" is the sure way.

## 4. Ready-made sheet path with a turnaround as the third reference (from_sheet, place=True) - run 1, 11.2 min
reference_breakdown.jpg, reading taken from work\parts_dev\sample_c\parts (parts_from). Steps now: plan_from_sheet (parts_plan.json from the sheet's part names,
7 built + 6 listed; words then corrected by hand in scripts\dev_parts_v2_run.py V2["sheet"], gloves length wrist, stockings colour auto) ->
turnaround from parts\reference.png (seed 1 passed first time: work\parts_v2\sheet\turnaround.png) -> each part with template + its own picture +
the same view of the turnaround, exclusion list -> settle_sheet -> tidy_sheet -> fit_parts -> breakdown/overview/sheet.json.
Old (work\parts_pipeline\final\sheet\parts_overview.jpg) against new (work\parts_v2\sheet\parts_overview.jpg, parts_stacked.png), judged
against the illustration on the sheet:
 - neckerchief: old huge, hanging to the hips -> new at the collar, right size (front right; the BACK view is a guessed copy of the front knot
   with the star on the back: wrong, in old and new).
 - frilled garters: old at hips AND knees AND ankles -> new at the top of the thighs in front (with ribbon ends hanging), but the back view has
   two bands (hips and thighs). Half right.
 - stockings: old knee-high -> new thigh-high with garter straps (right). Colour auto: #565353 -> #898582 (the illustration's grey; right).
 - gloves: old elbow-long -> still drawn long by klein, cut at the wrist by "length": "wrist" (right).
 - jacket, swimsuit, boots: right in both (new jacket has the turned-up white cuffs).
 Front view: old 3 of 7 parts at the right place and size, new 6 of 7 (frills half). Back view: new 5 of 7 (neckerchief wrong, frills doubled).
 The garments stay as faithful as before (each part still has its own picture as a reference).
- Overview of a read sheet showed the Japanese names (boxes for missing glyphs) in the text column: now the plan's words.

## 5. Runs of the three illustration characters (work\parts_v2\sample_a, sample_b, sample_c) - log
- Sample A run 1 (stopped by me in the leak pass): turnaround seed 4 (both legs alike: thigh-highs with fishnet tops - klein, as expected).
  BUG found: the leak pass (settle_leaks) compares the parts AS DRAWN, and a left-only stocking (04) and a right-only knee sock (09) are both
  drawn on both legs -> "09: 다른 파츠(04, 05, 10)가 109% 섞여 있어 다시 그립니다", three redraws wasted and the sock would have been cut away.
  Fix: _apart(plan parts) = pairs with opposite sides; leaks(..., apart) does not compare them (settle_leaks, tidy's one-view redraw, settle_sheet).
  Run restarted with --redo=09 (log work\parts_v2\run_sample_a.log), then Sample B and sample_c (run_chars2.log).
- Sample A (work\parts_v2\sample_a, 11.0 min for the restarted run; parts_overview.jpg, parts_stacked.png, turnaround_sides.png), against the illustration:
  * side: 04 stocking left, 09 knee sock right, 10 thigh straps right -> front and back views: thigh-high on her left leg, knee sock + straps on
    her right leg. 2 of 2 legs right in 2 of 2 views (old run: both legs thigh-high, 0 of 2). Side view = her left leg (stocking), as designed.
  * length: 09 "knee" cut 38/30/42 % (klein drew the "knee-high sock" thigh-high again). Cut edge clean. WRONG still: the sock's fishnet band
    sat at the top of the drawn thigh-high and is cut away with it; the illustration's sock has it at its top under the knee.
  * turnaround_sides.png: legs composed from the parts - agrees with the parts (legs 2 of 2), shoes kept. turnaround.png itself still has both alike.
  * colour: 01 scarf auto #292629 -> #292944 (navy black of the illustration). By eye the scarf is now navy with purple ends; the teal lining
    is not there (one colour only), so not what the illustration shows - call it no gain.
  * not from the new keys, still wrong: the scarf's back view is a hooded cape (klein), the mesh sleeves are ragged, scarf fringe on the dress.
- Sample B (work\parts_v2\sample_b, 20.7 min):
  * side: 05 bandage right arm, 06 rope right thigh -> on her right arm / thigh only in front and back (2 of 2 parts; old run: both arms, rope
    drawn on both thighs in 1 of 3 views). The back view of the rope is a rope round the thigh this time.
  * length: 05 "elbow" from the shoulder, 47/50/43 % cut: bandage from shoulder to elbow as in the illustration (1 of 1).
    07 socks "knee": drawn SHORTER than the knee -> left as drawn, noted. In front and back the boots cover them entirely, so the navy sock tops
    the illustration shows above the boots are missing (0 of 1; a length key cannot lengthen).
  * turnaround_sides.png: arm and thigh from the parts, agrees.
- sample_c (work\parts_v2\sample_c, 10.3 min; same seeds and words as the old run -> the same drawings):
  * length: 04 gloves "wrist" 53/47/51 % cut -> short gloves with bare wrist before the cuff, as in the illustration (1 of 1).
  * colour: 06 stockings auto #3e3d41 -> #847f7c, translucent grey as in the illustration (1 of 1).

## 6. After the coordinator's message (GUI editor: gui_parts.py)
- Lengths per kind exactly as the editor offers (LENGTH_KINDS): arm lengths for gloves / top / dress / bodysuit, leg lengths for legwear /
  footwear, both for accessory / frill / other; any other kind with a length is refused by part_keys (Korean sentence).
  top / dress / bodysuit: the length is that of the SLEEVES, kept from the shoulder, and only cloth lying on the arms is cut
  (cut_length limb_only) - before this a line across the arm would also have cut the body of a jacket below it.
- Keys without drawing: fit_parts runs on every from_illustration / from_sheet from full_<view>.png (the layers as drawn, after leak pass and
  tidy). Test scripts\dev_parts_v2_rerun.py keys on a copy of sample_c: gloves length forearm, boots length ankle, frill side left, stockings
  colour #7a5c86 -> applied, pictures drawn by ComfyUI: 0; keys set back -> layers byte-identical to the drawn ones, 0 pictures.
- words / kind: parts_gen.json keeps per part "drawn_with": {"words", "kind"}; a part whose words or kind differ on the next run is drawn again
  (only that part; then leak pass and tidy as after any redraw). The turnaround is NOT drawn again for that (redo "turnaround" does it).
  Test scripts\dev_parts_v2_rerun.py words (words of sample_c 05 changed): "words 나 kind 가 바뀐 파츠는 다시 그립니다: 05", part 05 drawn again;
  the leak pass and tidy that follow any redraw drew 8 more pictures (05 once more, three tries at the jacket's old leak, single views) - 9 in all.
- Sleeve test (scripts\dev_parts_v2_rerun.py sleeve): sample_c jacket "length": "elbow" -> sleeves end at the elbow in all three views, the body
  of the jacket untouched, 20/23/20 % cut, 0 pictures drawn. First try left a scrap of the white cuff in the side view (it lay beside the arm,
  over the hip): pieces beyond the line that hung only on cut cloth now go too. Picture: work\parts_v2\_dry\_sleeve_row.png.
- All four result folders run again with the final code (run_refresh.log): 0 pictures drawn, the same fit notes, 0.1 min each.

## 7. End state
- ComfyUI (pid 45040, started by me) stopped; port 8188 free. Unity never started. No build_package run (out=None everywhere).
- Results: work\parts_v2\{sample_a,sample_b,sample_c,sheet}\ parts_overview.jpg, breakdown.png, parts_stacked.png, turnaround.png,
  turnaround_sides.png (sample_a, sample_b), sheet.json + layer folders, parts_plan.json (v2 keys), parts_plan.final.json (the plan copied from final).
- Still wrong / not done: see the final report (two-colour gradient not done; colour auto wrong on Sample B skirt and choker when asked;
  a length cannot lengthen; cut removes a top band; side view of a sided part is not split; back views guessed by klein stay wrong).
