# sheet3d notes (shoes / sides / hanging pieces / "side" key)

Started 2026-12-20. Scope: edit only kk2vrc/sheet.py, kk2vrc/raster.py; new files scripts/dev_sheet3d_*, work/sheet3d/*.

## Setup
- Copies: work/sheet3d/s3d_sample_a, s3d_sample_b, s3d_sample_c (from work/parts_pipeline/final/*). sheet.json "name" changed to s3d_<c>
  so the build's work folder is work/sheet_s3d_<c> (NOT work/sheet_final_<c>, which belongs to the others).
- "before" pictures: work/parts_pipeline/final/_previews_final_{sample_a,sample_b,sample_c}.jpg
- Facts found while reading:
  - final sheet folders have NO left.png/right.png except sample_a 02_dress (parts_gen drops side pictures for limbs/small parts,
    note in sheet.json "측면 그림은 3D에 쓰지 않았습니다"). The side drawings exist at parts/<NN_slug>/layer_left.png (432x1024, half size).
  - avatar foot states (profiles/sample_avatar/config.json foot_states): flat = {"High heels_OFF":100}, low = {} (as is), high = {"High heels_ON":100}.
    Card path: heel.mark() writes group["set_shapes"] = [{"mesh": path, "shape", "value"}] -> Unity builder makes a MA Shape Changer.

## Tools made
- scripts/dev_sheet3d_fit.py <sheet> <out> [--before] [--shots views,feet,sides] [--no-verify]: fit + recipe + Blender pictures + numbers, no Unity (~40-60 s).
  --before uses work/sheet3d/sheet_before.py (= kk2vrc/sheet.py as found; raster_before.py likewise).
- scripts/dev_sheet3d_metrics.py: torn flank triangles / seam colour step / streak energy, measured on a written recipe.
- scripts/dev_sheet3d_preview.py: copy of blender/preview_fit.py + body shapes of the recipe + shots feet_*, upper_left ...
- scripts/dev_sheet3d_strip.py: pictures side by side.

## Baseline (sheet.py as found), work/sheet3d/before/<c>/ (preview/*.png, metrics.json, fit.log)
- sample_c: torn 520 of 2406 flank triangles (74.0 cm2); seam edges 1821, alpha mismatch 216, colour step 18.7; flank streak v 9.7 h 4.5
  (leotard 251 torn, jacket 258 torn)
- sample_a:  torn 180 of 1977 (20.9 cm2); seams 2752, alpha mismatch 498, step 16.6; streak v 18.7 h 11.8 (dress 172 torn)
- sample_b:  torn 222 of 1947 (18.3 cm2); seams 2104, alpha mismatch 210, step 44.2; streak v 14.3 h 6.7 (top 222 torn)
- sample_a scarf chains: hang0/1 3 bones, hang2 11 bones, hang3 10 bones (HANG_JOINT 0.07), pull .15 spring .35 immobile .2 limit 60.
- Shoes: side drawings (parts/*/layer_left.png) show: sample_a = wedge sole, sample_b = block heel boots, sample_c = high heel ankle boots.
  All drawn over the avatar's foot AS IT IS, which already is a heel pose (sole 17.7 deg, toes 2 cm over the floor, heel ~6.5 cm).
  picture: work/sheet3d/dbg_shoes_pictures.jpg

## Plan
- Sides: baked side charts (per body group trunk/legL/legR/armL/armR, seen from +x and -x alone), filled from front/back where they
  look at the surface at >= ~17 deg, real side picture laid over where it agrees per region, band in between filled in chart space.
- Shoes: voxel volume per foot = per-height convex hull of the foot (toes closed) inflated + side silhouette under the foot
  (sole/heel) within the foot's footprint; surface nets; charts from 6 sides.
- Hanging: fewer bones in long chains, chest anchor by rule, PhysBone values by sway-check experiment.

## Sides - done (first version), 2026-12-20
- Metric corrected twice: "front and back have cloth at that height" is judged on the body triangles NEXT to the flank
  (turned 17-45 deg), per side; trunk flank only where |x| > 5 cm (cleavage / crotch face sideways too).
  Baseline with the final metric: sample_c torn 130 of 2172 (37.8 cm2), seam alpha mismatch 282, step 19.1;
  sample_a 59 of 2134 (10.2 cm2), mismatch 498, step 16.6; sample_b 16 of 1373 (7.7 cm2), mismatch 210, step 44.2.
- sheet.py now: _Atlas = charts (front/back pictures + baked charts), meshes register UVs with atlas.later(), atlas.finish() packs.
  _side_chart (per body group trunk/leg/arm x left/right view), _front_back (F_LOW 0.33), _fill_rows (mirror fill of the band
  neither sees), _over (real side picture, regional agreement AGREE_WINDOW 4 cm, comes in from facing 0.70 to 0.90),
  _skirt_chart for the skirt's two side quarters (reads front/back at the same share across the outline).
  raster.py: render_pixels(), sample_linear().
- After (work/sheet3d/a1/<c>): sample_c torn 24 (13.4 cm2), mismatch 100, step 8.2; sample_a 23 (2.7 cm2), mismatch 334, step 13.3;
  sample_b 3 (1.7 cm2), mismatch 73, step 26.2. Pictures a1/<c>/strip.jpg, strip2.jpg (before | after).
- Seen: leotard/jacket/top flanks clean; sample_a skirt side continuous flowers; sample_b skirt side filled (front has a white belt,
  back has none: the band between is a mirror blend, looks made-up but not torn). Remaining: pink line down sample_a's leg in the
  side view = a flat hanging card of the dress seen edge-on.

## Shoes - in progress (2026-12-20, second session; resumed after a usage-limit cut)
- Process check on resume: no Blender, no batch unity_builder Unity. The three Unity.exe seen belong to the user's editor on
  <아바타 Unity 프로젝트> (main + two "AssetImportWorker" children that carry -batchMode too): never touch them.
- Test copies got side pictures for the footwear layers: scripts/dev_sheet3d_sidepics.py copies parts/<layer>/layer_left.png
  (x2) to <layer>/left.png and mirrored right.png. parts_gen does not hand these on today -> needed from parts_gen.
- sheet.py: _is_footwear, _surface_nets, _shoe_volume, _shoe_charts, _shoes; build() makes <layer>_shoe and spares the foot
  from _shell (spare=). Source kept in work/sheet3d/_shoes_code_a.py + _b.py, applied by _patch_shoes.py (re-runnable).
- Volume = per-height convex hull of the foot (closes the toes) + offset, + side silhouette under the foot within the foot's
  outline from above (+4 mm welt), + silhouette behind the heel (tapered to the ankle), heel narrowed to the back picture's width.
- Tried and dropped: silhouette also before the toes -> a box over the toes, because the side drawing shows the OTHER foot too,
  drawn a little ahead. Toe stretch limited to 1 cm.
- Results so far (work/sheet3d/a2/<c>/feet.jpg): sample_a wedge slip-on good (V opening kept); sample_b block heel boots, sample_c
  heeled ankle boots readable. Logged: sample_a "wedge 46 mm", sample_b "heel 32 mm", sample_c "heel 34 mm", lowest point +17..19 mm.
- Open: (1) upper too tight after a wrong grid-bias correction (socks poke through) - measured with work/sheet3d/_dbg_shoe.py:
  median 1-2 mm off the skin instead of 4; (2) ledge at the shoe's top rim = hull bridging the hollows beside the Achilles
  tendon -> blend to the true section near the rim; (3) sample_b right shoe logged "wedge", left "heel" (gap test flaky).
- Metric note: 08_shoes "torn 2" in a2 is an artefact (the foot's shell is spared, the _shoe mesh is not counted).
- Foot state: pictures are drawn over the avatar's foot as it is ("low", 17.7 deg), shoes fit that -> plan: pin that state with
  set_shapes (all heel shapes 0) on the footwear group and write recipe "foot" floor (MA Floor Adjuster) at the sole's lowest point.
- Shoe upper offset calibrated by measurement (_dbg_shoe.py, signed distance of the upper from the foot): SHOE_BIAS 0.9 gives
  p10 ~3.9 mm / median ~4.8 mm for a wanted 4 mm (bias 0.5: p10 3.1; the "-1.25 cell" try: median 1-2 mm, socks poked through).
  Rim: top 3 cm limited to the leg's own offset surface (geo.Surface.signed), last 8 mm flush with the layer's shell
  (before: shoe 2.4 mm wider than the shell at the rim, visible ledge on sample_b's boots).
- Heel/wedge test now = air under the arch >= 8 mm (the first test gave "wedge" for sample_b's right shoe).
- a2 pictures after these: work/sheet3d/a2/{sample_b,sample_c,sample_a}/feet.jpg (toes hidden 3/3, sole 3/3, heel 2/3 = sample_b block
  heel + sample_c high heel, sample_a = wedge as drawn).
- Applied work/sheet3d/_patch_rest.py: _hanging (HANG_BONES 5, HANG_SWAY by length, chest anchor by rule), _feet (set_shapes pin +
  recipe "foot" floor), fit() helper, convert() uses fit(); Body.carry removed again (legs are drawn as the avatar stands).
- sample_b 06_thigh_strap: "side": "right" set in the copy (front picture has the strap on the picture's left = wearer's right; the
  generator ALSO drew a rope at the other hip in front and only that rope in the back picture - drawings disagree).
- scripts/dev_sheet3d_sway.py: several variants of the hanging settings as outfits of one package, one Unity build + one sway session.
  Running: work/sheet3d/sway1 (old / b5 / imm / new) on sample_a scarf+dress.

## Hanging pieces - sway experiments (sample_a scarf + dress, batch Unity, real PhysBone code; no mending)
- Why they failed: (1) long chains had a bone every 7 cm (scarf ends: 11 and 10 bones) and (2) pull 0.15 / immobile 0.2 is so
  weak that EVERY hanging chain is left behind by its whole length in the walk test; sway.py's mending raises pull up to 0.6
  at most, which was enough for the short ones but not for an 11-bone chain. Anchor was already the chest (hang_from).
- work/sheet3d/sway1/sway.log (walk swing of scarf hang2 / hang3, limit 0.36 m):
  old 11/10 bones pull .15 imm .2: 0.696 / 0.639 | 5 bones, same values: 0.532 / 0.495 | 11 bones pull .2 imm .45: 0.608 / 0.553
  | 5 bones pull .2 imm .45: 0.354 / 0.338 (passes, no margin). Short pieces (0.10-0.25 m) trail in all four.
- work/sheet3d/sway2/sway.log (5 bones): pull .3 imm .3/.5 -> long 0.217/0.210, dress panels 0.187/0.196 (limit .17/.18, fail),
  short 0.075/0.072 (limit .09/.07); pull .4 imm .3/.5 -> all pass (long 0.146, panels 0.148/0.153, short 0.055);
  pull .3 imm .5/.6 -> all pass, thin (panels 0.158/0.164); pull .45 imm .4/.6 -> long 0.097, panels 0.114, short 0.041;
  pull .2 imm .6/.7 -> panels fail; gravity .4 instead of .15: no help.
- Chosen: HANG_BONES 5; HANG_SWAY short->long: pull .45->.3, immobile .4->.5, spring .3, gravity .15, limit 60->50 (HANG_SLOW 0.6 m).
- Skirt chains (_loose, pull .2 imm .3) also trail before mending (0.27-0.34 vs 0.25) - left to sway.py's mending as before.
- Fallback test without side picture and without "kind" (work/sheet3d/s3d_noside = sample_c socks+shoes): recognised by the folder
  name, wedge down to a flat floor built (62 mm under the heel), but the shoe's sides are a row fill between front and back
  pictures (buckle smeared, drawn toes visible in the front texture): a3/noside/feet.jpg. -> side picture really needed.
- "side": "right" on sample_b 06_thigh_strap: strap only on the wearer's right thigh in a3/sample_b/views.jpg (the stray rope on the
  other hip is gone), log line "worn on the wearer's right side only".

## Full builds, first round (work/sheet3d/out/build_<c>.log, python kk2vrc_sheet.py build work/sheet3d/s3d_<c> --out work/sheet3d/out)
- sample_a: pose check 15 poses, 7 pieces: 0 with skin through, 4 minor, 1 improved. Sway: 7 findings at first (all skirt chains
  KK_02_dress_sway*, "trails", mended x3 by sway.py), 0 after mending. NO hanging chain in the findings (scarf hang2/hang3 pass
  unmended). 184 s.
- sample_b: pose check 10 pieces: 0 through, 2 minor, 2 improved. Sway: 7 at first (skirt chains), 0 after mending. 181 s.
- sample_c: pose check 8 pieces: 1 with skin through (04_gloves, 52 spots 4.4 mm in arm poses - gloves layer, to be compared with
  the baseline), 1 minor. No sway chains. 102 s.
- recipe check: groups clothes:08_shoes has set_shapes [High heels_OFF 0, High heels_ON 0] on mesh "Body all"; recipe "foot":
  state low, floor y 0.0152, adjust_floor true.
- After that round: (a) shoe weights of single-toe bones merged into the toes' bone (the avatar has toe finger bones; the shoe
  would have bent with each toe), (b) shoe points pushed out of the skin after smoothing (pose check said "touching 50 spots,
  2.0 mm" at rest; _dbg_shoe min distance now 3.1 mm, rim flush with the shell). -> rebuild needed (second round).

## After the first build round (2026-12-20, later)
- Baseline pose check for sample_c (sheet_before.py, work/sheet3d/before_verify_sample_c.txt): also "1 with skin coming through"
  (04_gloves) -> the gloves finding is old, not from this work.
- Pose check vs shoes: verify.run moved the shoe by 5-8 mm at the toes (its probes between separate toes count as skin above
  the cloth; "repaired 08_shoes_shoe 7.6") -> ragged toe caps in a4/<c>/feet.jpg. Fix: sheet._shoes_stay() after the check gives
  the shoe its made shape back and holds moved inner cloth under its surface (0 points needed that in all three).
  a5/<c>/feet.jpg = with pose check + this fix: toe caps clean, no sock through.
- Metric: flank region now starts 3.5 cm above the ankle (the shoe replaces the shell below). Baseline recomputed:
  sample_c torn 130 of 2146 (37.8 cm2), seams 2748, alpha mismatch 282, step 19.1, streak v 11.0 h 4.6
  sample_a  torn 59 of 2104 (10.2 cm2), seams 2752, mismatch 498, step 16.6, streak v 18.2 h 12.0
  sample_b  torn 16 of 1313 (7.7 cm2), seams 2104, mismatch 210, step 44.2, streak v 15.7 h 7.1
  (seam edge counts before/after are not comparable across the shoe change: before, the footwear layer's seams ran over the
  whole foot; the _shoe mesh is not measured.)
- Second build round started (final code) -> work/sheet3d/out/build_<c>.log; a6/<c> = final code without pose check for the numbers.
- Leftover in the builder project: Assets/_KK2VRC/s3d_swaytest (sway experiments), s3d_sample_a/sample_b/sample_c (builds) - same as
  every build of the tool leaves its folder there.

## Final state (2026-12-20)
- Second build round, final code (work/sheet3d/out/build_<c>.log, packages work/sheet3d/out/s3d_<c>/s3d_<c>.unitypackage):
  sample_a 182 s: pose check 0 through / 4 minor / 1 improved; sway 7 findings at first (skirt chains only, x3 pull by sway.py),
    0 after mending; hanging chains unmended: scarf hang2 0.217 m, hang3 0.208 m (limit 0.36), hang0/1 0.042/0.041 (limit
    0.09/0.07), dress hang2/3 0.132/0.138 (limit 0.17/0.18); bow swing of the scarf ends 7-8 cm (not rigid).
  sample_b 174 s: pose check 0 through / 2 minor / 2 improved; sway 7 at first (skirt), 0 after; thigh strap chain 0.043 m.
  sample_c 100 s: pose check 1 through (04_gloves, same in the baseline) / 1 minor; no sway chains.
- Numbers, final code without pose check (work/sheet3d/a6/<c>/metrics.json) against before/<c>:
  sample_c torn 130 -> 21 of 2146 (37.8 -> 7.8 cm2), alpha mismatch 282 -> 87, colour step 19.1 -> 6.6, streak v 11.0 -> 10.4, h 4.6 -> 6.3
  sample_a  torn 59 -> 23 of 2104 (10.2 -> 2.7 cm2), mismatch 498 -> 327, step 16.6 -> 13.8, streak v 18.2 -> 16.2, h 12.0 -> 9.8
  sample_b  torn 16 -> 5 of 1313 (7.7 -> 5.0 cm2), mismatch 210 -> 72, step 44.2 -> 11.5, streak v 15.7 -> 12.4, h 7.1 -> 8.5
  sample_b's 5 = 3 on the top + 2 big triangles at the boots' top edge (y 0.29) that appeared when the boots got a side picture
  (its top edge is drawn lower than in front/back).
- Contact sheets (top row before, bottom row after; front, left, back, then feet left / three-quarter / back):
  work/sheet3d/contact_sample_a.jpg, contact_sample_b.jpg, contact_sample_c.jpg
- Still wrong: see the final report (skirt side fill streaky on sample_b; toe texture shows the toes the front drawing has;
  no-side-picture fallback ugly; heel only as drawn over the as-is foot, no switch to the "high" state).
