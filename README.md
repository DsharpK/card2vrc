# card2vrc — A tool that turns the outfits and hair of a character card into a package for VRChat avatars

[한국어 ReadMe](README.ko.md)

**This tool was made for personal use, and the conversion results are not distributed.** The conversion results, the character cards and the data of the target avatar are not in this repository (see "Not in this repository" below).

> A Windows tool that turns the outfits and hair of a character card into a drag-and-drop VRChat avatar outfit package, with automatic pose and PhysBone checks. Given only a character card (PNG) and an output folder, it runs the game export, the fitting to the avatar's body shape, the pose and sway verification and the Unity build by itself, and produces a `.unitypackage` that only needs to be dragged and dropped, together with a report for review. Planned, implemented and verified with Claude Code.

The repository is named `card2vrc`. The code and the commands keep `kk2vrc`, the name used during the work.

## What and why

The goal was to put a particular character's outfit on the VRChat avatar I use (a commercially sold avatar base). I judged that generating a 3D outfit directly from a 2D illustration with AI would have difficulty producing a complex outfit at a usable quality without manual work, so I put that method on hold. Instead I decided to take the human-made meshes, UVs, textures and sway bones from a Koikatsu character card that recreates the same character. The Koikatsu body mesh has the same structure whatever the card, so once a "game body → avatar body" correspondence has been built, it can be used for other cards as it is.

The requirements set at the start were as follows (`docs/PLAN.md`).

- Make it a **repeatable tool**, not a one-off manual job. Given only a character card and an output folder it is automatic to the end, and running it again does not use AI.
- It runs both as a window and from the command line. The result must be finished by dragging a prefab onto the avatar, and no scripts go into the package.
- The target avatar is separated into a profile, so that the structure allows other avatars to be added.
- For a card whose result is not satisfactory, only the settings file (`overrides.json`) is edited and the tool is run again.

After the card route was finished, I built a second route, **image (three-view sheet, parts breakdown sheet) → 3D outfit**, for outfits that have no game card. This route uses local image generation models, and its results are rougher than those of the card route.

## Main features

**Card route** (no generative model, deterministic)

- Card parsing: reads the game data attached after the PNG (MessagePack blocks) without the game, identifies the outfit sets (coordinates), clothing parts, accessories and the mods used, and reports mods that are not installed.
- Automatic game export: launches the game through the export plugin's file-request mechanism and has it export every outfit set. If no result appears, it cleans up the process after a time limit. For the same card, the previous export is reused.
- Fitting: matches the game skeleton to the avatar's humanoid joints, registers the game body to the avatar body with per-region transforms and surface alignment, and then transfers that deformation to the clothing, hair and accessories. The weights of close-fitting areas are replaced with those of the avatar's base body, while the bone chains of skirts, hair and ornaments are kept and attached to the avatar's bones.
- Pose verification and correction: bends the model into 15 poses, finds clipping (mesh penetration), pushes the clothing out, and records the results in a table.
- Foot shape: detects whether the shoes were made on the assumption of a heel, chooses the state of the avatar's foot blendshapes, and corrects the height so that the sole touches the ground.
- Sway (PhysBone motion): carries over the game's DynamicBone values with the same mapping as the VRChat SDK's DynamicBone → PhysBone conversion, and after the build plays them back with real PhysBones to check and correct them.
- Unity batch build: creates a prefab per outfit set that contains lilToon materials, Modular Avatar components (Merge Armature, menu and Object Toggle, Shape Changer, Floor Adjuster), PhysBones and colliders, and exports them as a `.unitypackage`. Asset IDs are fixed by path so that importing a rebuilt package replaces the existing assets.
- Report: gathers the previews, the missing mods, the basis for the foot shape decision, the part × pose clipping table and the sway check results into a single `report.html`.

**Image route** (uses local models, no external services)

- Three-view sheet method: trains an outfit LoRA from a single illustration (kohya), draws the three-view sheet in one pass over front, side and back depth images of the base body (ComfyUI, SDXL family + depth control), and then builds the 3D outfit from layers in which only the fabric has been cut out. The 3D stage runs deterministically, without a generative model.
- Parts breakdown method: builds a parts list with a tagger and a local vision-language model (Qwen2.5-VL). After the user corrects the list, an editing model (FLUX.2 klein) draws the three-view sheet and a three-view picture of each part, and the tool goes on to make the breakdown sheet and the 3D outfit.
- Breakdown sheet reading: reads an existing outfit breakdown image with OpenCV and the OCR built into Windows, splits it into per-part pictures and metadata, and redraws a breakdown sheet in the same format.

## Processing flow and structure

```
Card route
  Card PNG ─ card.py ─ modcheck.py ──────────────── lists of outfit sets and parts, missing mods
           ─ game_export.py (game + export plugin) ─ body.glb, outfits/NN/outfit.glb, textures, physics.json
           ─ bundle.py / glb.py ─ fit.py (+ profile.py, geometry.py) ─ meshes, weights and bones fitted to the avatar's body shape
           ─ heel.py ─ verify.py ─ cover.py ─ assemble.py ─ recipe.py ─ files handed over to Unity
           ─ unity_build.py ─ (Unity batch) PackageBuilder.cs ─ .unitypackage
           ─ sway.py ─ (Unity batch, play mode) SwayCheck.cs ─ correct → rebuild → recheck
           ─ report.py ─ report.html, overrides.json, preview/

Image route
  Illustration ─ sheet_learn.py (kohya LoRA) ─ sheet_gen.py (ComfyUI three-view sheet, layer cut-out) ──────┐
  Illustration ─ parts_gen.py (tagger → qwen.py supplements → [a person edits the list] → klein.py draws) ──┤
  Breakdown image ─ parts.py (+ ocr_win.py) ─ parts_gen.py ─────────────────────────────────────────────────┤
                                                                                                            └ sheet.py (+ raster.py) ─ then the same verification and build as the card route
```

It consists of a Python package of 32 modules (about 16,000 lines), 8 Unity editor scripts (about 2,800 lines) and 51 development scripts.

| Module | What it does |
|---|---|
| `kk2vrc.py`, `kk2vrc.bat` | Entry point of the card route. With no arguments it opens the window; with a card and `--out` it runs from the command line |
| `kk2vrc_sheet.py`, `kk2vrc_sheet.bat` | Entry point of the image route (`learn`, `draw`, `cut`, `build`, `template`, `parts`, `parts-sheet`, `parts-from`, `breakdown`) |
| `kk2vrc/pipeline.py` | The whole card → package flow. A single function that both the window and the command line call |
| `kk2vrc/card.py`, `modcheck.py` | Card parsing (decodes MessagePack directly), comparison against the installed mods |
| `kk2vrc/game_export.py` | Launching, monitoring and terminating the game; reuse of exports |
| `kk2vrc/bundle.py`, `glb.py` | Reading the exported bundle and glb files into numpy arrays |
| `kk2vrc/profile.py` | Reading the avatar profile (skeleton, base body mesh, blendshapes, material settings) |
| `kk2vrc/fit.py`, `geometry.py` | Fitting and mesh geometry (closest point, smoothing, registration) |
| `kk2vrc/heel.py` | Foot state selection, floor height |
| `kk2vrc/verify.py`, `cover.py` | Pose verification and correction; coverage judgement and base body Shrink proposals |
| `kk2vrc/assemble.py` | Assembling the sway values, colliders and menu groups |
| `kk2vrc/recipe.py`, `unity_build.py` | Writing the files for Unity; preparing the builder project and running the batch build; handling package IDs and timestamps |
| `kk2vrc/sway.py` | Sway check job creation, measurement, verdicts, automatic correction |
| `kk2vrc/report.py` | `report.html` |
| `kk2vrc/gui.py`, `gui_parts.py` | Conversion window, parts list editing window (tkinter) |
| `kk2vrc/sheet.py`, `raster.py` | Sheet → 3D (body-hugging fabric, skirts, hanging pieces, shoes); orthographic rasterizer |
| `kk2vrc/sheet_gen.py`, `sheet_learn.py` | Tagging, drawing and cutting out the three-view sheet, outfit LoRA training |
| `kk2vrc/parts.py`, `ocr_win.py` | Breakdown sheet format, reading and redrawing; calling Windows OCR |
| `kk2vrc/parts_gen.py`, `klein.py`, `qwen.py` | Parts list rules; drawing with the editing model and position measurement; description model worker |
| `kk2vrc/unity_bridge.py`, `unity_dev.py` | For development: sending requests to an open Unity editor |
| `unity_scripts/builder/PackageBuilder.cs`, `SwayCheck.cs` | The package build and sway playback that run in the builder project |
| `unity_scripts/ProfileExporter.cs` | Avatar profile export (menu `Tools > KK2VRC > Export Avatar Profile`) |
| `unity_scripts/DevBridge.cs`, `PlayCheck.cs`, `CheckShots.cs`, `TestScene.cs`, `SceneSave.cs` | For development: import, screenshot and playback checks in the avatar project |
| `blender/preview_fit.py`, `preview_bundle.py` | Headless Blender preview renders |
| `scripts/build_exporter.py`, `check_unity_scripts.py` | Building the export plugin; offline C# compile check |
| `scripts/dev_*.py` | Test, measurement and experiment scripts for each stage |

## How to run

### Requirements

It is Windows only (process monitoring, Windows OCR, batch files). The following is the configuration used in development; other versions were not tested.

| What | Purpose |
|---|---|
| Python 3.12 + numpy, scipy, Pillow, opencv-python, onnxruntime (tkinterdnd2 is optional) | The tool itself |
| Koikatsu main game + BepInEx | Card export. Use the game and the cards that you have yourself |
| KKBP export plugin (`github.com/kkbp-dev/kkbp`, v2026.12.15, MIT) | Download the source, build it yourself with `scripts/build_exporter.py --deploy` and put it into the game |
| Unity 2022.3.22f1 | Package build, sway check |
| VRChat Avatars SDK, Modular Avatar, NDMF and lilToon from the avatar project | Copied into the builder project on the first run (tested: SDK 3.10.7, MA 1.20.1, NDMF 1.15.4, lilToon 2.4.1) |
| Blender 5.2 | Preview renders (without it, use `--no-preview`) |
| Image route only: ComfyUI, kohya sd-scripts, WD tagger (ONNX), model files | NoobAI-XL 1.1 + depth control-lora, FLUX.2 klein 4B, Qwen2.5-VL 7B. Tested with 12 GB of graphics memory |

### Setup

1. Copy `config/settings.example.json` to `config/settings.json` and fill in the paths: `game_dir` (`<game folder>`), `unity_editor`, `blender_exe`, `avatar_project` (`<avatar Unity project>`), and, when using the image route, `tagger_dir` and the `comfy_dir` and `kohya_dir` of `sheet_generator`. `unity_builder_project`, `kkbp_source` and `work_dir` are paths relative to this folder, so the folder can be moved.
2. Create the avatar profile. Put `unity_scripts/ProfileExporter.cs` into `Assets/_KK2VRC/Editor` of the avatar project, write the avatar root name and the output folder (`profiles/<name>/unity`) into `Library/KK2VRC/profile_request.json`, and run the menu `Tools > KK2VRC > Export Avatar Profile`. This script does not change the scene or the project. Then write the base body mesh name, the objects to turn off when the hair is turned on, the foot state blendshapes and so on into `profiles/<이름>/config.json` (see `profiles/example/config.json`). The profile is data extracted from the avatar, so it is not included in the repository.
3. Download the KKBP source into `third_party/kkbp`, build the export plugin with `python scripts/build_exporter.py --deploy` and put it into the game's `BepInEx/plugins/KKBP`. This plugin folder is added to the game folder (deleting it restores the original state), and request and result files are written to `BepInEx/config` during an export.

### Window

Double-click `kk2vrc.bat`, or drag a card PNG onto it. Choose the card and the output folder and press `변환 시작` ("Start conversion"). The image route is under `그림으로 만들기…` ("Make from an image…") in the same window.

### Command line

```
python kk2vrc.py "card.png" --out "output_folder"
python kk2vrc.py a.png b.png --out out --outfits 0,2       several cards, only outfit sets 0 and 2
python kk2vrc.py a.png --out out --heel high --shrink no   options fixed

python kk2vrc_sheet.py learn <illustration> <name>                          outfit training
python kk2vrc_sheet.py draw <illustration> <sheet folder> --style <name>    three-view sheet
python kk2vrc_sheet.py build <sheet folder> --out <output>                  sheet → package
python kk2vrc_sheet.py parts <original art> <sheet folder> [--out <output>] parts breakdown method
```

For a card seen for the first time, the game starts once and closes by itself, and the run took 3 to 9 minutes. Running the same card again took 1 to 3 minutes. The results are `<character>.unitypackage`, `report.html`, `overrides.json` and `preview/` under `output_folder/<character>/`. In Unity, import the package and drag the outfit set prefab onto the avatar root.

The options, the keys of `overrides.json`, the sheet folder format and the breakdown sheet format are in [`docs/USAGE.md`](docs/USAGE.md) (Korean).

## Automatic verification

Instead of looking at one render and saying "it works", the tool was made to move the model by itself and record the results as numbers.

**Clipping check (`verify.py`).** After fitting, the avatar and the clothing are bent into 15 poses (arms, elbows, wrists, fists, knees, sitting, legs apart, ankles, neck, waist) with the same weights as Unity (linear blend skinning).

1. In the standing pose, it finds places where the skin under the clothing touches or rises above the clothing surface and pushes the clothing out. It looks not only at the base body vertices but also at the middles of faces.
2. For each pose, it finds places where the skin comes out of the clothing and pushes the clothing out, and keeps that correction only when it made things better.
3. Areas where clipping still remains and that are completely covered by the clothing are only proposed as candidates for the base body's Shrink blendshapes. The tool asks separately after the conversion and applies them only when the answer is yes (the default is no).

Places that are bare skin by design (the fingers in fingerless gloves, the toes in open-toe shoes) are not counted as clipping.

**Sway check (`sway.py`, `SwayCheck.cs`).** Physics problems cannot be seen from still poses alone, so the built prefab is actually played back with the VRChat SDK's PhysBone code in play mode in the builder project.

- Motion: arms down → standing still → one 0.6 m step forward → head 45° → bending 40° and straightening up. Each phase of the motion waits until every strand has stopped (15 seconds at most).
- The same prefab is played back once more without colliders, to tell what was pushed out by a collider from what hangs down under gravity.
- Verdicts: `pushed` (a collider pushed the end of the strand by more than 2 cm or 15 % of the strand length), `restless` (does not stop), `trails` (falls far behind during the one step), `slow` (takes more than 2.5 seconds to stop), `stuck` (does not return to its place), `frozen` (has several segments but does not move).
- Correction: for `slow` and `trails`, pull and gravity are raised by the same multiplier and the prefab is actually played back again, and only the smallest multiplier that removes the problem is applied. For `pushed`, the colliders of that strand are removed. After a correction the package is rebuilt and checked again.
- Limits: 60 fps, and the prefab alone (without the PhysBones of the avatar itself, animations or other players).

**Report (`report.html`).** For each outfit set it contains the previews, the vertex count of each part and "피부 밑 정점(전 → 후)" ("vertices under the skin (before → after)"), the basis for the foot shape decision (the slope and sole thickness of the game shoes, the slope of each foot state of the avatar, the sole height), the part × pose clipping table (number of protruding vertices · deepest point in mm, fit error, amount of corrective movement), the strands flagged by the sway check and what was fixed, and still and walking pictures. The purpose is to let a person see the basis for each decision and overturn it with `overrides.json`.

## Development process — How it was made with Claude Code

The code and documents in this repository were written by Claude Code. I did not write the code myself. I did the following.

- I set the requirements and the scope: a repeatable tool, a window and a command line, a package that is finished by drag and drop, the profile structure.
- I set the criteria for judgement and the priorities: "clipping visible in the T-pose must not be missed", "base body Shrink is the last resort and must not be applied automatically", "feet are flat by default, heels are detected, and the basis must be visible in the report", "intermediate outputs must also have a finish fit for a person to look at".
- I looked at the results myself and gave feedback: I found the sway problem in Unity play mode, rejected the first draft of the image route, and raised a suspicion about the cause ("isn't it that the tag analysis did not work?").
- I set the constraints: only add to the game folder and the avatar project and do not modify existing files, do not touch the open scene, do not send the results outside.

### The plan was written and approved before work started

`docs/PLAN.md` is the plan I approved before implementation. It contains the confirmed facts (card composition, avatar composition, environment), the design decisions and their reasons, a table of risks and countermeasures, the acceptance criteria for each stage, the unverified items, and the rules for proceeding while I was away (no installs that are not on the list, no modifying or deleting existing files, when blocked record it and move on to the next independent task).

- The repository of the export plugin was newly created, so the decision was not to use the release binary. After the source is reviewed, it is built directly with the C# compiler included in the Unity editor (`scripts/build_exporter.py`, no separate installation), and the build is refused if the version pinned in the settings differs from the version of the source.
- There are also places where the plan and the implementation diverged. The plan intended to do the fitting with Blender scripts, but the implementation is Python code built on numpy and scipy (`fit.py`), and Blender is used only for preview renders. Robust Weight Transfer and MA Mesh Cutter, which were written in the plan, were not used, and the package versions confirmed at planning time (SDK 3.10.6, Modular Avatar 1.19.0, NDMF 1.15.1) also differ from the versions actually tested.

### An incident that a still render cannot show: the tail flipped to the front

When I looked at the result of the first card in Unity play mode, the hair and ribbons floated as if weightless and the tail was hanging in front of the body. Verification up to then had been only still renders and pose verification, so the physics had never been looked at.

- Root cause analysis: the PhysBone solve was computed separately for the built prefab and the problem was reproduced. Because the game's body colliders had been carried over as they were, 11 of the 42 strands were pushed out by colliders even when just standing. A strand that starts inside a collider is pushed every frame and rotates as a whole. The tail tip moved 56.6 cm in the calculation, which matched the value measured in play mode in the open avatar project (55.7 cm). The converted pull values were far too weak (skirt 0.03), and gravity was effectively 0. The game's "floor" collider had been brought in as a sphere tens of metres in size.
- Conversion fix (`assemble.py`): the ad hoc approximation formula was discarded, and the mapping that the VRChat SDK uses when converting DynamicBone to PhysBone was followed (version 1.0 and Advanced, Pull = elasticity, Spring = 1 − damping, Immobile = inert, stiffness → angle limit, per-segment values as curves over depth). The floor sphere is excluded, the thickness of the limb colliders is matched to the avatar, and segments that lie inside a collider in the default pose have their radius reduced or set to 0. In the static check, "strands buried more than 3 mm inside a collider" went from 8 of 42 to 0 of 40.
- Check added (`sway.py`, `SwayCheck.cs`): the sway check described above was built and put into both the card route and the image route. The requirement was "reflect this in the program in advance so that this kind of problem does not happen again".
- The check tool itself also went through a separate review. The review revealed that strands whose "time to stop" had been reported as 2.5 to 2.8 seconds, because it was cut off by the length of the wait phase, actually took 4.2 to 8.7 seconds. The fixed wait was therefore changed to "until every strand has stopped (15 seconds at most)".
- Rule from then on: a change that touches swaying parts is confirmed by playback, not by a still render.

### Clipping verification: looking only at vertices misses cases

The requirement was "the program must bend the model into several poses by itself and verify and correct clipping". At first it only counted whether base body vertices had come out of the clothing, and it missed cases where the skin rises 0.x mm through the middle of a face of coarsely meshed clothing. So the middles of faces are checked as well, and parts where the texture has holes and places covered by other clothing are excluded. Because I defined the Shrink keys, which shrink the base body, as the "last resort", the tool only proposes them and asks.

### Shoe heel detection

The default foot shape of the target base body is already raised as if wearing heels, and the flat foot is made with a blendshape. From the slope of the footbed and the sole thickness of the game shoes, the tool judges whether they are "shoes made on the assumption of a heel", chooses the closest foot state, and turns that key on only while a part that touches the feet is worn (`heel.py`). In the flat-foot state the feet float above the ground, so a floor height correction goes in together with it. The basis for the decision appears as it is in the report.

### Image route: root cause analysis after the first draft was rejected

I rejected the first draft, which drew a T-pose separately for each direction, assessing it as "the result of not understanding the concept of a three-view sheet". The causes found afterwards by measurement and the countermeasures are as follows.

- Drawing the three views separately produces outfits that differ from each other → the front, side and back depth images in an A-pose (arms at 45°) are placed on one sheet and drawn in one pass.
- IP-Adapter burned the colours and tinted the background → it is turned off (`reference_weight` 0), and the design is reproduced by LoRA training on a single illustration split into 12 pieces.
- Tagging only one full-body image drops small elements such as `see-through`, because they fall short of the threshold (0.35) → the tags of zoomed-in partial images are merged (agreement in 2 or more images), and for clothing whose colour was read differently in each zoomed-in image the colour word is removed (`merge_looks`, `settle_colours`).
- At kohya's default of 75 tokens the caption was cut off and the outfit tags did not go into training → the outfit tags are placed at the front of the caption and `--max_token_length=225` is used.
- The generator draws extra side views in the empty space between the views → everything outside the allowed zone of each view is fixed to white from the start (`_zone`).
- The front and back legs are drawn differently from each other → the legs of the back view are filled in by flipping the front view (`_same_legs`).
- The cut-out step took white clothing and see-through fabric for skin and erased them → large pure white areas, and large areas that have the same brightness as skin shadow but lower saturation, are kept as fabric.

### Comparing local models and recording what was "not adopted"

- The per-part pictures are drawn with FLUX.2 klein 4B. Several combinations of prompt and reference images were tested (for example, the method of having the model fix the three-view sheet in place gave 0 usable images out of 14). The method chosen was not "the part alone, like a product photo" but having the model draw "the base body three-view sheet wearing only one part" and then erasing the base body. klein has no depth control, so the base body shifts by a few pixels. The base body position is therefore measured on every drawing, and if it exceeds the threshold the picture is drawn again with a different seed.
- The problem that white clothing could not be told apart from the light grey base body was solved by having the base body drawn in a key colour that is not in the outfit (magenta or green).
- Qwen-Image-Edit 2509 was tested as a candidate drawing model and was not adopted. Its front view of the three-view sheet followed the original artwork more faithfully, but 0 of 8 part pictures were usable and the base body position was off by 3 to 12 px. The experiment script (`scripts/dev_parts_v3_qwen_edit.py`) was kept as a record.
- The description model that supplements the parts list (Qwen2.5-VL 7B) did not work with the built-in text generation node of the tested ComfyUI 0.18.1 (four causes were confirmed in the source), so it runs as a separate worker process that loads and uses that code without modifying ComfyUI (`qwen.py`). The question format was also settled by experiment: when asked to fill in a blank the model makes things up, so it is asked two or three times with choices that include "none", in a different order each time, and the answer is used only when all the answers agree.
- In measurement, of the 43 facts that a person would have to correct, the tagger alone got 20.5 right, and adding the description model got 29 right. With the same prompt, when a person corrected only the wording of the list, 6 of 6 images came closer to the original artwork. The conclusion was therefore that what decides quality is the wording of the list, not the drawing model. The tool now stops once after building the list so that the user can correct it, and an editing window for this (`gui_parts.py`) was built.

### The problem where the render did not change after re-import

A package was fixed and imported again, but the result stayed the same. The cause was that Unity does not re-read a mesh when the modification time of the files inside the package is a fixed value (1970). This was fixed by recording the build time in the step that fixes the asset IDs (`unity_build.stable_guids`).

### Keeps running after the folder is moved

The settings `unity_builder_project`, `kkbp_source` and `work_dir` were changed to be read as paths relative to the tool folder (`settings.INSIDE`), so that the whole folder can be moved or renamed.

### How it was built

- A test script was kept for each stage (`scripts/dev_*.py`). For the windows there are checks that open them without a person (according to the work notes, `dev_gui_parts_test.py` passed 237 items and `dev_gui_parts_dialog.py` passed 51 items), and breakdown sheet reading is scored with test images that vary in size, compression, language and layout (`dev_parts.py`).
- Long experiments were carried out while writing down, in a progress note for each task, what was tried, how many images out of how many worked, and what was discarded (`docs/notes/`). A subagent was once cut off by a usage limit without reporting, so from then on they were required to leave notes.
- Implementation and review were separated. For the sway incident, the root cause diagnosis, the implementation of the check tool and the review of the check tool were run as separate tasks. In the parts route, the position error and cut-off of the outputs were judged separately, and then a stage was added that takes those findings and fixes them.
- For things that had only been judged by eye, such as the quality of the 3D side surfaces, numeric measures were created (number of torn side triangles, colour difference at the seam). Example: the torn triangles of one test outfit went down from 130 to 21.

## Not in this repository

The conversion does not run with this repository alone. The items below either cannot be uploaded for rights reasons or have to be prepared by each person.

| Not included | Reason |
|---|---|
| Conversion results (`.unitypackage`, previews, actual reports) | The cards used for testing carry a no-redistribution condition, and mods that come from other games are mixed in. The results are used for personal use only |
| Character cards, game files, mods | They are other people's copyrighted works |
| Avatar profile data (`profiles/<name>/unity`) | It is the vertices, weights, blendshapes and bone structure of the base body, hair and clothing exported from a paid avatar. Each person creates it from their own avatar with `ProfileExporter.cs` |
| Reference illustrations, example breakdown sheets, and the sheets, training data and LoRAs made from them | They are artwork from commercial games and artwork made by other people |
| Builder Unity project (`unity_builder/`) | It consists of copies of the VRChat SDK, Modular Avatar and lilToon, and build caches. It is created from the avatar project on the first run |
| Source of the export plugin and the built DLL | It is another project's code. Only the repository address and the version are written down, and each person builds the DLL against the game's assemblies |
| Names of the test subjects | In the code and the work notes, the names of the cards and pictures used for testing were replaced with `sample_a`, `sample_b` and `sample_c`, and the name of the avatar profile with `sample_avatar` |
| Work folder (`work/`), output folder (`output/`), model files | They are intermediate outputs and caches that come from the items above |

Koikatsu is an adult game, but what this tool handles is fitting the clothing and hair meshes and textures contained in a card to a different base body.

## Limitations and known issues

- It was tested only on this PC's configuration (the installed copy of the game, Unity 2022.3.22f1, Blender 5.2, the profile of one specific avatar). 3 cards (21 outfit sets) were tested.
- The quality of fully automatic results varies from card to card. Unusual parts are flagged in the report, and the approach is to fix them with `overrides.json` and run again.
- Sway is converted from the game's values, and the physics of the game and of VRChat are not the same. The sway check runs on the prefab alone at 60 fps, so how it feels inside VRChat has to be seen in person. Single-segment chains that swayed in the game with only an end point are not carried over and stay fixed.
- Where the requirements for standing and for bending conflict, such as the crotch crease in a sitting pose, standing takes priority.
- The tessellation and hair gloss of the game shaders are not carried over.
- Linking the clothing so that it follows the base body's body-shape blendshapes (chest, waist and so on) and VRM export were in the plan but were not built.
- The 3D output of the image route is rough. The sides are filled in by blending the front and back pictures, fabric hanging beside the body is a flat piece with no thickness, and see-through is not translucent but opaque fabric painted in "the colour of skin showing through". Hair, glasses and props are not made.
- In the parts breakdown method, the three-view sheet itself is drawn with the left and right sides the same. The description model fills in only part of what a person would correct, so a person has to check the list.
- Breakdown sheet reading does not read well images that have no lines dividing the cells or that are tilted, or images whose short side is smaller than 600 px. Only one real breakdown sheet made by another person was tested.
- There is no automated unit test suite or CI. Verification was done with `scripts/dev_*.py` and the checks built into the tool.

## Work period

December 18 to December 20, 2026 (based on the creation and modification times of the files being published). The plan was approved on the night of December 18. The card route was built on December 19, and the image route and the sway check on December 19 to 20.
