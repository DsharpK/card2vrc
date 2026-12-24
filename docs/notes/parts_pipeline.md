# parts pipeline (stage 1) - running notes

Goal: illustration -> (1) three-view turnaround on the body template, (2) one registered three-view layer per
outfit part. Code: kk2vrc\parts_gen.py, experiments: scripts\dev_parts_gen.py, pictures: work\parts_pipeline\exp\.
Every generation is logged with its full instruction in work\parts_pipeline\exp\log.jsonl.

## 0. Start (2026-12-20)
- ComfyUI was alive at :8188 (pid 41600 from the spike) - reused.
- Tagger output of the three characters: work\parts_pipeline\tags_<name>.json (whole / threshold 0.2 / 11 closer looks).
- Spike functions e6b/e6c (per-part layers, front view only) exist in work\klein_spike\exp.py but were never run
  (no output folders) - so the per-part question is really open.

## 1. Part list from tags (kk2vrc\parts_gen.py: read_tags, plan, write_plan, read_plan)
- Rules written (see docstring of plan). Print with: python scripts\dev_parts_gen_plan.py
- sample_c: 7 built parts (neckerchief, shrug jacket w/ sailor collar, leotard, half gloves, frills[check], thighhighs w/ garter
  straps, boots) + hair, hair bow, halo, glasses, prop listed unbuilt. Misses: jacket colour (no tag), "hair ornament" (diamond),
  stockings called black (are grey). 'skirt' (1 look) correctly kept out as "maybe".
- sample_a: 5 built (scarf, dress w/ obi, see-through sleeves, mismatched legwear, shoes) + hair, hair ornaments, ears/tail.
- sample_b: collar, shirt, skirt w/ suspenders+belt, arm bandages, rope thigh strap, socks, boots; "arm guards" (kote, 2 looks only:
  really a pouch) is listed with use:false. Misses: the red neck ribbon and the striped sash bow (tags "red ribbon",
  "striped bow" cannot be told from the hair ribbon -> folded into hair ornaments, with a note).

## 2. P1 - one part, three views at once (1808x1024), 2 seeds, pictures work\parts_pipeline\exp\p1, sheets exp\_p1_<who>_<way>.jpg
Wordings in scripts\dev_parts_gen.py WORDINGS.
- a (bare template + illustration, "dress all three only in <part> of the character in image 2"), sample_c 7 parts x 2 seeds:
  mannequin stays light grey and nothing else is left on in 14/14; front/back shift 0-3 px; SIDE view shifts 2-16 px
  (boots s2, stockings s2: the side mannequin is redrawn 10-14 px to the right, seen in exp\_peek_left.png - the
  measurement is right). Fidelity: swimsuit, boots, scarf, stockings fine; JACKET IS GENERIC (buttons, striped hem, no big
  white sailor collar, no white cuffs) 0/2; gloves long instead of half 0/2; frills differ between views / broken 0/2.
- b (turnaround edited in place, no template): 0/14 usable. Mannequin turns dark/see-through grey (grey change 32-66),
  boots/gloves/stocking ghosts stay, shifts up to 16 px. The jacket itself is the character's (sailor collar, cuffs).
- b2 (turnaround = image 1, bare template = image 2): mannequin darker (grey change 23-68: cannot be cut), in place mostly
  (0-8 px), leftovers in about half (boots stay with jacket/gloves/scarf, skin-coloured thighs with stockings). Part is
  the turnaround's own. Not usable as is.
- c (bare template = image 1, turnaround = image 2, "put only <part> of image 2 on the mannequins of image 1"):
  mannequin stays light (grey change mostly 4-20), the part is the turnaround's own (sample_c jacket: sailor collar, white
  cuffs) BUT other clothes leak in, mostly in the side and back views: sample_c clean 3/14 (swimsuit x2, boots s2);
  sample_a 1/10 (dress keeps scarf+sleeves, scarf keeps the dress, shoes keep the whole upper outfit in side/back).
- a on sample_a (5 parts x 2 seeds): nothing else left on 10/10, mannequin light 10/10 (dress pictures grey change 22-30).
  dress = a generic kimono WITH wide sleeves (words did not say sleeveless) 0/2; long scarf plausible, back differs s2 1/2;
  see-through sleeves 1/2 (s1 adds a sheer back panel); asymmetric legwear NOT asymmetric 0/2 (s2 adds fishnet shorts);
  white sandals hardly drawn / white on white, side view shifted 11-15 px 0/2.
- So far: a = clean and registered but generic for complex parts; c = the right garment but dirty. b, b2 out.

## 3. P2 - turnaround: illustration vs A-pose redrawing vs both as the reference (exp\_p2_<who>.jpg, 3 seeds each, words = tagger rules uncorrected)
- Seed 3 moves the FRONT and BACK mannequins 12-16 px in every variant and character (the same seed did in the spike):
  the shift comes with the seed (noise), not with the reference. Seeds 1 and 2 stay within 0-2 px (front/back).
- sample_c: from the illustration the jacket came out GREEN / teal in 3/3 - the tagger words had no colour for the jacket
  ("cropped long-sleeved shrug jacket"), klein took the neckerchief's green. -> rule added: colour from the tagger's faint
  scores ("blue jacket" 0.027 vs "black jacket" 0.002), parts_gen.colour_scores. From the A-pose redrawing the jacket is
  blue with the white collar, BUT the braids hanging over the arms are painted as orange braided sleeves in 3/3 (and 3/3
  with both pictures). A-pose is worse.
- sample_a: no visible gain from the A-pose picture (same generic short hood-scarf, fishnets on both legs, asymmetry lost).
- sample_b: no gain either; "black knee-high socks" + "white knee-high boots" gives black thigh-highs in all 9.
- Decision: the turnaround is drawn from the illustration itself. The A-pose step costs 13 s, adds a picture nobody checks,
  and brings hair into the clothes.
- measure_shift details: a straight lower leg fits at any shift along itself (dy 15-16 reported on good pictures), and white
  boots count as "bare" and fit nowhere (error 5-6). parts_gen.check() therefore uses only fits with error <= 2 and only
  dx of the lower legs, plus the outline median.

## 4. P1b - more ways, sample_c (exp\_p1b_sample_c_<way>.jpg)
- c2 = c + the other parts named as unwanted ("Leave every other piece of image 2 away: no boots, no gloves ..."):
  clean 12/14 (c: 3/14). Left: jacket back view gets blue shorts / a blue smear (2/2), frills missing in the back view (2/2).
  Parts are the turnaround's own (jacket with white sailor collar and cuffs, short gloves, stockings with garter straps).
- aap = a with the A-pose redrawing as image 2: same generic buttoned jacket as a (0/2), long gloves. No gain.
- a3 = bare template + illustration + turnaround (3 pictures), "dress only in <part> of the character in image 2 ... image 3
  shows how the whole outfit sits on these mannequins: take only <part> from it ... no <other parts>": sample_c 12/14 good -
  jacket 2/2 (sailor collar + white cuffs, no leak), swimsuit 2/2, stockings 2/2 (garter straps; a skin-coloured patch on the
  thigh above them comes along from the turnaround), boots 2/2 (side view 7-13 px off), gloves 2/2, scarf 2/2, frills 0/2
  (front + side only, nothing in the back view).
- d = per view (688/432/688 x 1024), bare view + the same view of the turnaround + exclusion list: mannequin stays within
  0-2 px in every view incl. the side (boots side 9 px) - the best registration of all ways - but seed 2 darkens the front and
  back mannequin (grey change 27-65: seed-bound, the spike's E4b seed 2 did the same), and the views are drawn without
  knowing each other: jacket BACK view drawn with the front's buttons, swimsuit back = a front. 3 generations per part.
  sample_c seed 1: 5/7 clean, 2 with leftovers (neckerchief with the jacket, panties with the stockings).
- Cutting (klein.cut_layer): with the mannequin 2-6 px off, the plain difference leaves slivers of the body's outline all
  over the layer (exp\_peek_cut.jpg). Added `slack` to cut_layer (compare with the template's range within n px):
  slivers gone (exp\_peek_cut_slack.jpg), but WHITE cloth near the outline goes with them: the jacket's white cuffs and
  collar, the white frills. White/light grey cloth on a light grey mannequin on white is the weak point -> P4 tries a
  mannequin in a key colour (klein.keyed / unkeyed / cut_keyed).

## 5. P1c (sample_a, a3 and c2) and P4 (mannequin in a key colour) - 02:15
- sample_a a3 (template + illustration + turnaround, exclusion list), 2 seeds x 5 parts: clean and specific 4/10.
  dress 1/2 (s1 good: the real dress, but a see-through sleeve and arm bands come along; s2 a generic wide-sleeved
  kimono), scarf 1/2 (s1 back view = the whole dress; s2 a long black scarf/cape alone, teal lining, purple ends: good),
  sleeves 1/2 (s2 clean mesh sleeves; s1 back view brings the dress's back yoke), legwear 0/2 as the character's (both legs
  the same, front opaque black / back fishnet - not the same thing in the three views; nothing else left on though),
  shoes 0/2 (white sandals nearly invisible on the light mannequin, side view foot 11-12 px off).
  pictures: exp\_p1c_sample_a_a3.jpg
- sample_a c2 (template + turnaround only): 3/10, the same failures plus more leaks (dress s1 with sleeves+thigh strap,
  scarf s1 = whole outfit in side and back). a3 >= c2 on both characters -> a3 is built.
- P4: the template recoloured (klein.keyed: body magenta or green, pale backdrop of the same hue), way-a wording with
  "<key> mannequin", 2 seeds, sample_c (magenta) / sample_a (green) / sample_b (green). exp\_p4_key_colour.jpg (_p4_view_a/b/c.jpg)
  * the mannequin stays as well as the grey one (front/back 0-3 px; side view 3-13 px for leg/foot parts; sample_b turnaround
    7/12/16 and boots 7-16: no better).
  * cut by colour (klein.cut_keyed) is CLEAN: the white sailor collar + cuffs, white frills, sample_b's white shirt and white
    boots, sample_a's white sandals all come out whole, no outline slivers, and it does not matter that the body moved 3 px.
    With the grey mannequin these were lost. 16/16 part pictures cut without holes or slivers.
  * "Bare parts of the body stay <key>, never skin-coloured" in the turnaround: no skin-coloured thighs any more (4/4 sample_c+sample_a).
  * price: see-through cloth takes the key colour (sample_a's mesh sleeves come out dark green; needs a despill), and the key
    must be a colour the outfit does not have (sample_c has a green scarf -> magenta; sample_a pink/purple hems -> green).
  * way-a failures stay way-a failures: sample_b top = a long white tunic (generic), skirt s1 side view with a red bra,
    sample_c stockings front view only thigh-to-knee, frills on one leg only.
  -> the key-coloured mannequin is built into parts_gen (plan json "key": auto = the hue the illustration has least of).

## 6. Built: key-coloured mannequin + way a3 + leak pass; first whole run (sample_c) - 02:30
- parts_gen now: plan "key" (auto -> klein.pick_key: sample_c magenta, sample_a green, sample_b green), turnaround and parts drawn
  over klein.keyed(template), measured on klein.unkeyed(...), cut with klein.cut_keyed (by colour; brightness test against
  the template so see-through cloth is not taken for body; despill takes the key's tint out of it).
  Part wording = a3 (template, illustration, turnaround_key.png) + "no <short nouns of the other parts>".
- sample_c run 1 (work\parts_pipeline\sample_c, 8.7 min incl. tagger; 30 s per 3-reference picture, 15 pictures):
  turnaround seed 1 shifts 1/1/1 px. Parts by my eye: gloves, frills, boots clean (3/7); neckerchief WITH frills (front, side);
  jacket WITH neckerchief, glove cuffs and (side) frills; leotard WITH a stocking (side, back band); stockings WITH black
  shorts (back). So 4/7 carried another part - worse than the P1b a3 experiment (12/14 clean, grey mannequin, hand
  phrases). Not separated which change did it (tagger words / key colour / the added "no skin colour").
  Boots side view 7 px after 4 tries: high heels lift the heel, the foot genuinely is elsewhere.
  Cuts on dark: clean edges, no slivers, no holes (the point of the key colour).
- Leak cross-check (parts_gen.leaks): two parts' layers showing the same colour at the same place = one carries the
  other's cloth; owner = the part with cloth at that height in more views, then the larger share of its own layer.
  On sample_c it found exactly the leaks seen by eye, owners right: 02<-01 21%, 02<-04 5-7%, 02<-05 10% (side),
  01<-05 42-49%, 03<-06 52% (side), 06<-03 46% (back). settle_leaks(): parts above 6% are drawn again (seeds 101.., the
  unwanted part named again), the cleanest kept, what is still shared is cut out of the non-owner's layer (note written).

## 7. Second agent (continuing) - 03:10
- Found: sample_a and sample_b had been run with a run() that did not yet call settle_leaks (no "leak" in their parts_gen.json),
  which is why the scarf's back view was the whole dress etc. Nothing new had to be invented for those: the leak pass exists.
- P5 (exp\_p5_sample_a_asym.jpg, exp\p5\log.jsonl, scripts\dev_parts_gen_asym.py): Sample A's two different legs by words in the
  turnaround instruction. w1 = "legwear that is different on the two legs: a black fishnet thigh-high stocking with a white
  lace top and garter strap on her right leg only, and a plain opaque black knee-high sock on her left leg only (the left
  thigh is bare)" + "The two legs are NOT dressed alike ..."; w2 = "one single black fishnet thigh-high stocking on her right
  leg and one single plain black knee-high sock on her left leg, with a thigh strap". 2 seeds each: 0/4 right. 2/4 symmetric
  as before, 1/4 one opaque + one fishnet thigh-high (front only; side and back views disagree), 1/4 one leg bare with a
  fishnet band. klein does not keep left/right differences on legs across three views -> stays wrong, not built in.
- New last pass parts_gen.tidy() / clean_view() (rules, no model) + per-view redraw (VIEW_TEXT):
  * bra on the SIDE view (sample_a 03/04, sample_b 01/06/08): cloth on the side view's breast (front 42 % of the silhouette at
    17-31 % of the height) while the part's front view has nothing on the chest -> cut pixel by pixel (the blob touches the
    sleeve, so by connected piece it was missed), and the view is drawn again alone with "no bra, no underwear".
    "no bra, no underwear" also added to PART_TEXT.
  * slivers: detached pieces of neutral grey 55-135 (measured 83-88 = the mannequin's shaded edge after the colour cut),
    thinner than 12 px, unlike the part's colour -> dropped.
  * side/back view reaching more than 5 % of the height beyond the front view's rows, kinds top/skirt/bottom/legwear/footwear
    only (sample_b shirt's white skirt flare in the back view).
  * TRIED AND DROPPED: cut what lies where the turnaround shows bare body. The turnaround's own views disagree (sample_b: knee
    socks in front, thigh-highs in side/back; no boots in the front view), the rule ate 30-66 % of good socks/boots/bandages
    and did not even catch the shirt's flare. exp\_tidy_dry.jpg shows the rules that stayed, dry-run on the old layers.
  * a view that is empty, lost > 50 % to leak cut + rules, or had a bra is drawn again alone (688/432 x 1024, bare view +
    illustration + whole turnaround), 3 seeds (201..), kept only if in place, not empty and cleaner.

## 8. settle + tidy on sample_a and sample_b (run2_settle.log) - 03:50
- sample_a (4.4 min): scarf drawn again (seed 102, leak 47 % -> 0 %): back view no longer the dress, BUT its new back view is a
  black diagonal strap + waist band, not a scarf seen from behind. Sleeves drawn again (seed 101): the side bra is gone
  (side view redrawn alone, seed 201), but in the FRONT view the see-through sleeves are now only outlines (the mesh was cut
  as body) and thin lines are left at the thighs (front, back). Legwear side redrawn alone: clean. Shoes front view redrawn
  alone: now there. Dress: the scarf's cloth was cut out of it -> ragged hole at the left hem (front). Legwear still the same on both legs.
- sample_b (9.8 min) went WRONG in two places, both fixed in code afterwards and sample_b run again (section 9):
  * leaks() took the rope strap (06) for the owner of the skirt (06's picture had the whole skirt in 3 views, and the skirt
    was the larger share of 06's layer) -> 32 % of the skirt's front cut away. Fix: MAJOR_KINDS - a main garment (dress, top,
    bodysuit, skirt, bottom) owns before a small piece; leaks(layers, kinds).
  * the same grey slivers / side bra in several parts counted as shared cloth -> boots, bandages, collar "carried" 3-4 parts
    and were re-rolled for nothing (3 x 30 s each). Fix: settle_leaks cleans slivers + bra (clean_view) before comparing.
  * collar back view: the largest piece was the outline of the whole back (a sliver) -> sliver rule no longer compares with
    the "main" colour; neutral grey 55-135 + thin is enough, up to 6000 px.
  * re-rolled strap 06 (seed 102) = a red bikini bottom with rope; re-rolled bandages 05 (seed 102) add white thigh bands.
    Re-rolling for leaks trades one fault for another about as often as it helps (sample_a 2 of 3 better, sample_b 1 of 5).

## 9. Final state of stage 1 (run2_sample_c.log, run2_sheet.log, run3_sample_b.log, run3_sample_c.log) - about 04:45
- leaks() owner rule, third version: region a large share (>= BOTH_SHARE 0.35) of BOTH layers -> main garment owns; else the
  larger share. (The plain "main garment owns" version reversed sample_c's good cases: neckerchief 71 % "carried the jacket".)
- sample_c (full run 16.4 min incl. 13 leak re-rolls that helped once; then settle again 4.5 min): by eye 4/7 parts clean
  (jacket, gloves, frills, boots - boots side view 7 px off). Neckerchief: front view only a fragment (28 % cut as jacket),
  back fine. Leotard: a stocking band left in the back view, a thin white line in the side view. Stockings: back view damaged
  (black shorts drawn with them were cut out, one thigh went too).
- sample_a: see section 8. 2/5 clean (legwear - but symmetric; shoes), dress usable with a ragged hole at the hem, scarf back wrong,
  sleeves' front view only outlines.
- sample_b after the second settle: collar, shirt, socks, boots usable (4/7). Skirt re-rolled (seed 103) now has a RED BRA and holes
  in front; bandages have extra thigh bands; rope strap is a red bikini bottom with rope and a doubled mannequin outline.
  The stacked picture shows bra + bikini: not the character. Worst of the three.
- sample_c_sheet (ready part pictures, dress_from_pictures, 5.3 min, 21 pictures): the most faithful result of all - bolero with
  white sailor collar and cuffs in 3 views, scarf, frills, gloves, boots recognisably the sheet's. Faults: seed 1 moved the
  FRONT mannequin 6-8 px in 6 of 7 parts (seed 2 passes but darkens the body, grey change 16-46 - harmless with the key colour);
  swimsuit comes out see-through grey and its side view is mostly lost in the cut; guessed side view of the frills has 4 rings
  instead of 3; guessed back views of gloves and boots are thin/faint.
- Lesson: re-rolling a whole part for a leak is a coin toss; per-view redraw (tidy) was right 5 of 6 times (sample_a 3/3, sample_b
  collar 2/2, sample_c leotard side 0/1). Ready part pictures per view beat everything drawn from the illustration.

## 10. Stage 2 (third agent): parts -> sheet layers -> package - 2026-12-20 about 09:00-10:20
- Code: parts_gen.py section 6 (LAYER_RULES, layer_pictures, sheet_layers, build_package, from_illustration, from_sheet).
  Driver: python scripts\dev_parts_gen.py run|layers sample_c sample_a sample_b sheet [--redo=03,tidy]. Backup of parts_gen.py before
  this stage: work\parts_pipeline\parts_gen_before_stage2.py.bak.
- sheet_layers: every built part -> <sheet folder>\NN_slug\front|back|left|right.png (2x LANCZOS of layer_<view>.png, right =
  left mirrored) + sheet.json "layers" (label = name_ko, loose/hang by kind, blend alpha for see-through words).
  Order = plan "layer" number, else kind rank. "extra_mm" (negative) takes each layer back to one 1.5 mm step above the
  layers its paint really overlaps (sheet.py stacks by list index; no edit to sheet.py needed).
- Layer-time rules (pictures in parts\ are not touched, only the copies for 3D): detached specks (< 0.4 % of the layer /
  40 px) and hairlines (nowhere thicker than 6 px) dropped; TUBE rule for gloves/legwear: front or back with < 60 % of the
  other's cloth is filled from the other mirrored (sample_a sleeves: front 53 % of back -> filled); see-through parts get alpha
  150 where the key colour shone through.
- Sheet names are parts_<name> (work\sheet_sample_b etc. already exist and convert() wipes work\sheet_<name>\fit).
- sample_a build 1 (180 s: 33 s Unity + 3 sway runs): log work\parts_pipeline\build_sample_a.log. 5 layers -> 5 switches. pose
  check 0 skin through / 4 minor; sway 10 findings -> 2 left (scarf ends). Preview out\parts_sample_a\preview: dress with
  floral print + obi recognisable, fishnets on both legs, white shoes. WRONG: the scarf's long ends are flat cards that
  stand out sideways with the arms in the T-pose preview (they hang from the upper arm); pink hem fragments of the dress
  float at the thighs as small flat cards; sleeves are patchy light grey, not black sheer.
- sample_b: parts 03 (skirt) and 06 (rope strap) drawn again by hand with seed 5 (scripts\dev_parts_gen_reroll.py sample_b 5 03 06;
  old pictures in sample_b\parts_before_reroll). 03: bra gone in front and back, still a red bra blob in the SIDE view. 06:
  seed 5 drew the whole skirt with the strap (82 % leak) -> settle_leaks(tries=0) cut it: front keeps a red band of the
  skirt's hem above the rope, back view empty, side fine (redrawn alone, seed 202). No bikini bottom any more.
- Builds (log work\parts_pipeline\build_rest.log; each 2-3 min: Unity 20-33 s + up to 3 sway runs; previews by the build's
  own headless Blender step): sample_b 158 s (7 layers, pose check 0 through / 1 minor, sway 4 -> 0), sample_c 122 s (7 layers,
  0 through / 6 minor, sway 0), sample_c_sheet 163 s (7 layers, 0 through / 4 minor, sway 2 -> 0).
- Seen in the previews (out\parts_<name>\preview\front|left|back.png):
  * sample_c: blue jacket, green neckerchief, black leotard, frills, thigh-highs, blue boots, LONG gloves - recognisable.
    Faults: green/white streaks beside the breasts (neckerchief side view), white hairlines on the legs in the side view,
    a ragged thigh top on one stocking, the boots' heels are gone (flat foot), leotard back is shorts-shaped.
  * sample_b (first build): clean white shirt with blue bow, red skirt with belt, rope straps, thigh-highs, white boots.
    Faults: RED BRA patch on the side of the breast (from the skirt's side view) -> rule added (LOW_KINDS: wide blob on
    the side view's breast of a part worn at the hips or below is cut), rebuilt; skirt sides ragged where the side
    picture disagrees; rope strap + white bandage bands on BOTH thighs; black thigh-highs instead of knee socks; no neck
    ribbon, no laced boots (old SDXL result output\sheet_sample_b2 has both, but smeared textures).
  * sample_c_sheet (ready pictures): bolero with white cuffs and collar, scarf with star clasp, frills, buckled boots are the
    sheet's own. Faults: socks came out KNEE-high (the sheet's are thigh-high with garter rings), the scarf is far too
    large (covers the chest down to the hips, back too), frills doubled at the knees, swimsuit thin grey (front torso
    partly, back only the briefs), gloves reach to the elbow instead of half gloves.
- Hairline rule changed from area/longest side to thickest place (distance transform, 6 px) - curved lines passed before.
- sample_a + sample_b rebuilt with the two rules (build_rest2.log).
- Rebuild (build_rest2.log): sample_a 159 s (0 through / 4 minor, sway 10 -> 2: the scarf ends), sample_b 156 s (0 through / 1 minor,
  sway 4 -> 0). sample_b: the side-breast rule cut 3149 px from the skirt's side view - the red bra patch is gone in the preview.
  sample_a: unchanged to the eye (scarf ends still stand out with the arms, pink hem scraps at the thighs, sleeves patchy grey).
- End of stage 2: four packages in work\parts_pipeline\out\parts_{sample_a,sample_b,sample_c,sample_c_sheet}. ComfyUI left running
  (pid 41600). No batch-mode Unity left. sheet.py / sheet_gen.py / parts.py / kk2vrc_sheet.py / README.md not edited.

## 11. Repair stage (fourth agent) - 2026-12-20, after the judge's findings
Backups before this stage: work\parts_pipeline\{parts_gen,klein,sheet}_before_stage3.py.bak. Script: scripts\dev_parts_gen_fix.py.
- P6 (exp\_p6_<who>.jpg: top = old turnaround, then seeds 1 and 2; exp\p6\log.jsonl has the instruction): the SAME turnaround
  wording, but the plan's words corrected by hand as a person would after a look at the illustration (CORRECTED in
  dev_parts_gen_fix.py, e.g. sample_c jacket "periwinkle blue cropped long-sleeved bolero jacket with a large white sailor collar
  and wide white turned-up cuffs"; sample_b + a part "red striped ribbon bow at the neck", socks "short navy blue socks that show
  just above the boots"; sample_a scarf "long black scarf wrapped around the neck, with teal lining and two very long ends that
  fade to purple"). 6 of 6 pictures clearly closer to the illustration than the tagger-word turnaround:
  sample_c 2/2 periwinkle jacket + white sailor collar + white cuffs + grey sheer stockings + star clasp + white frilled garters
  on the thighs + buckled boots (gloves wrist-length in seed 1, still long in seed 2); sample_a 2/2 long scarf with purple ends,
  sleeves in all views, pink hem panels (legs symmetric on purpose, shoes missing in the front view of seed 1);
  sample_b 2/2 choker, red neck ribbon, blue sash bow, thin black suspenders, rope on ONE thigh, short navy socks, boots with
  diamond trim (seed 1: skirt back is shorts-shaped; seed 2: side 9 px off, no suspenders on the back).
  -> the fidelity loss is in the WORDS, not in klein. Built: plan_check.jpg (plan beside the illustration), from_illustration
  (plan_only=True) stops after a new plan, "title" in the plan. The final runs use the corrected words (auto plan kept beside
  it as parts_plan.auto.json).
- Tagger on the turnaround, view by view (same log): it sees what the judge saw by eye - sample_a old: sleeves "back only",
  shoes "not in front", legwear thigh-high/thigh-high/pantyhose; sample_b old: boots missing in front, thighhighs only in back.
  Built: parts_gen.turn_views + judge in turnaround(settings=...): all-round kinds (legwear, footwear, gloves/sleeves) must be
  in all views or none and legwear/footwear length must agree, else next seed; what stays is written in red on the overview.
- check(): new zones trunk + thighs in klein.measure_shift, and half the outline's 90th percentile. Old pictures re-measured:
  sample_c 06 stockings side 2 -> 6 px (the judge: 7), sample_c 03 side 5, sample_b 02 side 7, sample_b 08 side 6, sample_a 01 side 18,
  sample_a 02 side 7; fronts and backs stay 0-4. Side views are now allowed 8 px in a three-view picture (SIDE_LIMIT), but every
  view over 4 px is drawn again alone in tidy, and what is still off is "bad_views" and not given to the 3D step.
- Holes: settle_leaks fills instead of cutting when the owner is worn OVER the part and the place lies inside the part
  (_cut_or_fill, nearest colour, max 48 px) - dry run sample_a dress: front 11 % filled / 3.5 % cut (before: all cut).
- clean_view: "band" (wide blob outside the kind's band of the body: sample_b skirt's red bra 14 % of the front) and "invented"
  (cloth at a height no other view of the part has AND bare in the turnaround: sample_b bandage thigh bands, 31 %).
- tidy: odd_views (one view whose extent or colour differs from two that agree) -> that view drawn again alone; LOST_LIMIT 0.5 -> 0.3.
- sheet_layers: side pictures only for dress/skirt/top/bodysuit/bottom and never for a bad view; a bad front/back of a tube
  part is replaced by the other mirrored; detached scraps under 1.5 % of a main garment dropped; neckwear gets
  "hang_from": "chest" (sheet.py: 7 lines in _hanging - long hanging pieces rooted on an arm go with the chest instead).
- pick_key prefers magenta on a near tie; notes of the pipeline no longer go onto breakdown.png; overview title font for kana/kanji;
  sheet path writes its guessed views as <view>_guessed.png into parts.json (shown as 추정 on breakdown.png).
- read_plan had its defaults behind a raise (dead code) - fixed.

## 12. Final runs from empty folders (work\parts_pipeline\final\<name>, packages out\final_<name>) - logs final_run1_aborted.log, final_sample_c2.log, final_run.log
- Plans: tagger plan kept as parts_plan.auto.json, parts_plan.json = that with the words corrected by hand (CORRECTED in
  scripts\dev_parts_gen_fix.py). So these results are "tagger + one human pass over the words", NOT unattended.
- sample_c first fresh run end to end 12.5 min (tagger 1 min, turnaround 1 try, 7 parts 8 tries, 4 leak re-rolls, 7 single side
  views, build 144 s). Seen: every three-view part picture had its SIDE mannequin 6-8 px off by the new measure, front/back
  1-4; each side redrawn alone came out at 0-1 px (7 of 7). Jacket now has the white sailor collar and white cuffs, stockings
  sheer grey with garter straps, frills are white garter rings on the thighs, boots with buckle. Still wrong: gloves reach the
  elbow ("short black wrist-length gloves" ignored), the neckerchief's picture carries the white sailor collar, its back view
  is a large teal triangle (flagged: colour differs; 3 single redraws did not change it), stockings had skin-pink thighs.
- After looking at that build, added: skin rule in clean_view (light orange-pink patches out unless the part's words name
  such a colour: sample_c stockings 5 %), tops no longer get hanging cards (the sleeves' overhang became flaps under the arms),
  side pictures only for skirts/dresses, with the hand's gap filled (_rows_filled) - a leotard's side picture is only its
  front half because the lowered arm hides the rest, and the 3D step read the hidden half as "no cloth" (ragged holes).
  Gloves rank under jackets (layer 4): elbow-long gloves over the sleeve hid the white cuffs.
- First batch aborted in sample_a's turnaround: half the outline's p90 read 33-40 px on a fully dressed figure (light cloth counts
  as bare mannequin, a cape beside the body). Now only used when >= 40 % of the outline is bare (P90_COVERAGE).
- sample_a turnaround: the tagger check sent seeds 1-3 back (shoes not in the front view / lengths differ), seed 4 passed.
- Final state (pictures looked at: final\<name>\parts_overview.jpg, breakdown.png, final\_previews_final_<name>.jpg):
  * sample_c 12.5 min fresh + 2.3 min tidy/rebuild + relayer. 7 parts = 7 toggles. Jacket with white collar + cuffs, grey sheer
    stockings, white thigh frills, buckled boots are there. Wrong: gloves elbow-long, neckerchief front carries the white
    collar and its back is a big teal triangle, leotard side seam ragged, stockings streaky from the side, toes on the boots.
  * sample_a 15.8 min fresh (turnaround 4 tries by the tagger check; scarf 4 tries + 3 refused leak re-rolls because of the side
    measure - since made non-blocking). 5 toggles. Scarf with purple ends in all three views, no wings (hangs from the chest),
    dress/sleeves/stockings/shoes consistent. Wrong: legs symmetric (on purpose), side view of scarf+dress smeared, pink
    streak down the leg from the side, sleeves patchy grey, sway check 13 -> 2 (scarf ends), toes.
  * sample_b 28.3 min fresh (choker drawn 4x + 3 refused re-rolls because 0.2 % "missing" limit - since lowered for small parts;
    green mannequin: slivers 11-58 % of the small parts, cut by rule). 8 toggles. Neck ribbon, sash bow, trimmed boots, navy
    sock tops, one-thigh rope in the turnaround. Wrong: shirt 02 is a tunic with a flare over the belly, bandages cover both
    whole arms, rope on both thighs + a rope round the back of the waist, ribbon bow also on the back of the neck, socks
    knee-high under the boots, skirt side torn, suspenders only in front.
  * sheet path 7.1 min (parts_from, 21 single views; every FRONT needed seed 2). Guessed views now on breakdown.png (marked).
    3D is the worst of the four: scarf huge front and back, swimsuit thin grey and incomplete, frills at hips/knees/ankle,
    socks knee-high and different per leg. Not repaired in this stage.
- Unity build_result.json says "toggles": 5 for sample_a's 5 layers (one per layer).
- Not done: shoe volume (sheet.py paints the foot mesh), unbuilt items on the breakdown, bands from bones, other bodies.
- ComfyUI (pid 41600, main.py on 8188) stopped at the end of the repair stage; no batch-mode Unity on unity_builder left.
