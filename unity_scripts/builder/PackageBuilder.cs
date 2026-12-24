// Builds the outfit package: meshes, lilToon materials, a ready-to-drop prefab, then a .unitypackage.
// Runs in the builder project in batch mode:
//   Unity -batchmode -projectPath <builder> -executeMethod KK2VRC.Builder.PackageBuilder.Run -kk2vrcJob <job.json> -quit
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using lilToon;
using nadena.dev.modular_avatar.core;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using VRC.Dynamics;
using VRC.SDK3.Avatars.ScriptableObjects;
using VRC.SDK3.Dynamics.PhysBone.Components;

namespace KK2VRC.Builder
{
    public static class PackageBuilder
    {
        private static readonly List<string> Warnings = new List<string>();

        public static void Run()
        {
            string jobPath = null;
            var args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
            {
                if (args[i] == "-kk2vrcJob") jobPath = args[i + 1];
            }
            if (jobPath == null)
            {
                Debug.LogError("KK2VRC: -kk2vrcJob <file> is missing.");
                EditorApplication.Exit(2);
                return;
            }
            var job = JObject.Parse(File.ReadAllText(jobPath));
            var resultPath = (string)job["result"];
            var result = new JObject();
            int code = 0;
            try
            {
                Build(job, result);
                result["state"] = "succeeded";
            }
            catch (Exception error)
            {
                result["state"] = "failed";
                result["error"] = error.ToString();
                Debug.LogError("KK2VRC: " + error);
                code = 1;
            }
            result["warnings"] = new JArray(Warnings.ToArray());
            File.WriteAllText(resultPath, result.ToString());
            if (Application.isBatchMode) EditorApplication.Exit(code);
        }

        public static void Build(JObject job, JObject result)
        {
            Warnings.Clear();
            var root = ((string)job["package_root"]).TrimEnd('/');
            if (!root.StartsWith("Assets/")) throw new Exception("package_root must be inside Assets/: " + root);
            if (AssetDatabase.IsValidFolder(root)) AssetDatabase.DeleteAsset(root);
            Folder(root);
            Folder(root + "/Textures");
            Folder(root + "/Materials");
            Folder(root + "/Meshes");

            var outfits = ((JArray)job["outfits"]).Cast<JObject>().ToList();
            var recipes = outfits.Select(o => JObject.Parse(File.ReadAllText(Path.Combine((string)o["recipe"], "recipe.json")))).ToList();

            // Textures first, in one go, so every material finds its texture already imported.
            var textures = new Dictionary<string, string>();
            var alphaTextures = new HashSet<string>();
            foreach (var recipe in recipes)
            {
                foreach (var pair in (JObject)recipe["materials"])
                {
                    var material = (JObject)pair.Value;
                    foreach (var key in new[] { "light", "dark" })
                    {
                        if (key == "dark" && (string)job["look"] != "game") continue;
                        var source = (string)material[key];
                        if (string.IsNullOrEmpty(source)) continue;
                        if (!File.Exists(source))
                        {
                            Warn("Texture file is missing: " + source);
                            continue;
                        }
                        if (!textures.ContainsKey(source))
                        {
                            var target = root + "/Textures/" + Path.GetFileName(source);
                            File.Copy(source, target, true);
                            textures[source] = target;
                        }
                        if ((string)material["blend"] != "opaque") alphaTextures.Add(source);
                    }
                }
            }
            AssetDatabase.Refresh();
            int maxSize = (int?)job["texture_max"] ?? 2048;
            foreach (var pair in textures)
            {
                var importer = AssetImporter.GetAtPath(pair.Value) as TextureImporter;
                if (importer == null) continue;
                importer.maxTextureSize = maxSize;
                importer.mipmapEnabled = true;
                importer.streamingMipmaps = true;
                importer.sRGBTexture = true;
                importer.alphaIsTransparency = alphaTextures.Contains(pair.Key);
                importer.SaveAndReimport();
            }

            var materials = new Dictionary<string, Material>();
            var built = new JArray();
            for (int i = 0; i < outfits.Count; i++)
            {
                built.Add(BuildOutfit(job, outfits[i], recipes[i], root, textures, materials));
            }
            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();

            var output = (string)job["output"];
            Directory.CreateDirectory(Path.GetDirectoryName(output));
            AssetDatabase.ExportPackage(root, output, ExportPackageOptions.Recurse);
            result["output"] = output;
            result["outfits"] = built;
            result["textures"] = textures.Count;
            result["materials"] = materials.Count;
        }

        private static JObject BuildOutfit(JObject job, JObject outfit, JObject recipe, string root,
            Dictionary<string, string> textures, Dictionary<string, Material> materials)
        {
            var name = (string)outfit["name"];
            var folder = (string)outfit["recipe"];
            var meshFolder = root + "/Meshes/" + Safe(name);
            Folder(meshFolder);

            var prefabRoot = new GameObject(name);
            var bones = new Dictionary<string, Transform>();

            // The part of the avatar's skeleton the outfit needs, with the avatar's own names and poses,
            // so that Modular Avatar can merge it bone for bone.
            foreach (JObject bone in (JArray)recipe["avatar_bones"])
            {
                var go = new GameObject((string)bone["name"]);
                var parentPath = (string)bone["parent"];
                go.transform.SetParent(parentPath == null ? prefabRoot.transform : bones[parentPath], false);
                go.transform.localPosition = V3(bone["position"]);
                go.transform.localRotation = Q(bone["rotation"]);
                go.transform.localScale = V3(bone["scale"]);
                bones[(string)bone["path"]] = go.transform;
            }
            var armature = bones[(string)recipe["armature"]];
            var merge = armature.gameObject.AddComponent<ModularAvatarMergeArmature>();
            merge.mergeTarget = new AvatarObjectReference { referencePath = (string)recipe["armature"] };
            merge.LockMode = ArmatureLockMode.BaseToMerge;
            merge.mangleNames = true;

            // Bones the avatar doesn't have: skirt, hair and accessory bones.
            foreach (JObject bone in (JArray)recipe["bones"])
            {
                var go = new GameObject((string)bone["name"]);
                var parent = (string)bone["parent"];
                go.transform.SetParent(parent != null ? bones[parent] : bones[(string)bone["avatar_parent"]], false);
                go.transform.localPosition = V3(bone["position"]);
                go.transform.localRotation = Q(bone["rotation"]);
                go.transform.localScale = V3(bone["scale"]);
                bones[(string)bone["name"]] = go.transform;
            }

            // Meshes, grouped the way the menu switches them.
            var groupOf = new Dictionary<string, GameObject>();
            var groups = ((JArray)recipe["groups"]).Cast<JObject>().ToList();
            var groupObjects = new List<GameObject>();
            foreach (var group in groups)
            {
                var go = new GameObject((string)group["label"]);
                go.transform.SetParent(prefabRoot.transform, false);
                groupObjects.Add(go);
                foreach (var mesh in (JArray)group["meshes"]) groupOf[(string)mesh] = go;
            }
            var rootBone = bones[(string)recipe["root_bone"]];
            int vertexTotal = 0, triangleTotal = 0;
            var usedNames = new HashSet<string>();
            foreach (JObject entry in (JArray)recipe["meshes"])
            {
                var meshName = (string)entry["name"];
                var stem = Path.Combine(folder, (string)entry["file"]);
                var positions = Floats(stem + ".positions.f32");
                var normals = Floats(stem + ".normals.f32");
                var uv = Floats(stem + ".uv0.f32");
                var boneIndex = Ints(stem + ".bone_index.i32");
                var boneWeight = Floats(stem + ".bone_weight.f32");
                int count = positions.Length / 3;
                var mesh = new Mesh { name = meshName };
                if (count > 65535) mesh.indexFormat = IndexFormat.UInt32;
                var vertices = new Vector3[count];
                var normalArray = new Vector3[count];
                var uvArray = new Vector2[count];
                var weights = new BoneWeight[count];
                for (int v = 0; v < count; v++)
                {
                    vertices[v] = new Vector3(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2]);
                    normalArray[v] = new Vector3(normals[v * 3], normals[v * 3 + 1], normals[v * 3 + 2]);
                    uvArray[v] = new Vector2(uv[v * 2], uv[v * 2 + 1]);
                    weights[v] = new BoneWeight
                    {
                        boneIndex0 = boneIndex[v * 4], weight0 = boneWeight[v * 4],
                        boneIndex1 = boneIndex[v * 4 + 1], weight1 = boneWeight[v * 4 + 1],
                        boneIndex2 = boneIndex[v * 4 + 2], weight2 = boneWeight[v * 4 + 2],
                        boneIndex3 = boneIndex[v * 4 + 3], weight3 = boneWeight[v * 4 + 3],
                    };
                }
                mesh.vertices = vertices;
                mesh.normals = normalArray;
                mesh.uv = uvArray;
                var submeshes = ((JArray)entry["submeshes"]).Cast<JObject>().ToList();
                mesh.subMeshCount = submeshes.Count;
                var meshMaterials = new Material[submeshes.Count];
                for (int s = 0; s < submeshes.Count; s++)
                {
                    var triangles = Ints(stem + ".triangles_" + s + ".i32");
                    mesh.SetTriangles(triangles, s);
                    triangleTotal += triangles.Length / 3;
                    meshMaterials[s] = MaterialFor((string)submeshes[s]["material"], (string)entry["kind"], job, recipe, root, textures, materials);
                }
                var boneNames = ((JArray)entry["bones"]).Select(b => (string)b).ToList();
                var boneTransforms = boneNames.Select(b => bones[b]).ToArray();
                mesh.boneWeights = weights;
                mesh.bindposes = boneTransforms.Select(b => b.worldToLocalMatrix * prefabRoot.transform.localToWorldMatrix).ToArray();
                mesh.RecalculateBounds();
                mesh.RecalculateTangents();
                var unique = Safe(meshName);
                while (!usedNames.Add(unique)) unique += "_";
                AssetDatabase.CreateAsset(mesh, meshFolder + "/" + unique + ".asset");

                var go = new GameObject(meshName);
                GameObject parent;
                go.transform.SetParent(groupOf.TryGetValue(meshName, out parent) ? parent.transform : prefabRoot.transform, false);
                var renderer = go.AddComponent<SkinnedMeshRenderer>();
                renderer.sharedMesh = mesh;
                renderer.bones = boneTransforms;
                renderer.rootBone = rootBone;
                renderer.sharedMaterials = meshMaterials;
                renderer.updateWhenOffscreen = false;
                renderer.localBounds = BoundsIn(rootBone, mesh.bounds, 0.25f);
                vertexTotal += count;
            }

            var settings = prefabRoot.AddComponent<ModularAvatarMeshSettings>();
            settings.InheritProbeAnchor = ModularAvatarMeshSettings.InheritMode.SetOrInherit;
            settings.ProbeAnchor = new AvatarObjectReference { referencePath = (string)recipe["probe_anchor"] };
            settings.InheritBounds = ModularAvatarMeshSettings.InheritMode.SetOrInherit;
            settings.RootBone = new AvatarObjectReference { referencePath = (string)recipe["root_bone"] };
            settings.Bounds = new Bounds(Vector3.zero, Vector3.one * 2.6f);

            // Colliders the swaying parts bump into.
            var colliders = new Dictionary<string, VRCPhysBoneCollider>();
            foreach (JObject entry in (JArray)recipe["colliders"])
            {
                var go = new GameObject("KKC_" + (string)entry["name"]);
                go.transform.SetParent(bones[(string)entry["avatar_parent"]], false);
                go.transform.position = prefabRoot.transform.TransformPoint(V3(entry["position"]));
                go.transform.rotation = prefabRoot.transform.rotation * Quaternion.FromToRotation(Vector3.up, V3(entry["axis"]));
                var collider = go.AddComponent<VRCPhysBoneCollider>();
                bool capsule = (bool)entry["capsule"];
                collider.shapeType = capsule ? VRCPhysBoneColliderBase.ShapeType.Capsule : VRCPhysBoneColliderBase.ShapeType.Sphere;
                collider.radius = (float)entry["radius"];
                collider.height = capsule ? (float)entry["height"] : 0f;
                // With this only the end of a swaying bone bumps into the collider, not the whole bone.
                collider.bonesAsSpheres = (bool?)entry["bones_as_spheres"] ?? false;
                colliders[(string)entry["name"]] = collider;
            }

            // Sway.
            var swayRoot = new GameObject("PhysBones");
            swayRoot.transform.SetParent(prefabRoot.transform, false);
            int swayCount = 0;
            var swaying = new List<(VRCPhysBone bone, JObject entry)>();
            foreach (JObject entry in (JArray)recipe["physbones"])
            {
                Transform target;
                if (!bones.TryGetValue((string)entry["root"], out target)) continue;
                var go = new GameObject((string)entry["root"]);
                go.transform.SetParent(swayRoot.transform, false);
                var bone = go.AddComponent<VRCPhysBone>();
                // An entry that does not say is version 1.1, simplified, immobile against all motion.
                bone.version = (string)entry["version"] == "1.0" ? VRCPhysBoneBase.Version.Version_1_0 : VRCPhysBoneBase.Version.Version_1_1;
                bone.rootTransform = target;
                bone.integrationType = (string)entry["integration"] == "advanced"
                    ? VRCPhysBoneBase.IntegrationType.Advanced : VRCPhysBoneBase.IntegrationType.Simplified;
                bone.multiChildType = VRCPhysBoneBase.MultiChildType.Ignore;
                bone.pull = (float)entry["pull"];
                bone.spring = (float)entry["spring"];
                if (entry["stiffness"] != null) bone.stiffness = (float)entry["stiffness"];
                bone.gravity = (float)entry["gravity"];
                bone.gravityFalloff = (float)entry["gravity_falloff"];
                bone.immobileType = (string)entry["immobile_type"] == "world"
                    ? VRCPhysBoneBase.ImmobileType.World : VRCPhysBoneBase.ImmobileType.AllMotion;
                bone.immobile = (float)entry["immobile"];
                bone.radius = (float)entry["radius"];
                float limit = (float)entry["limit_angle"];
                if (limit > 0 && limit < 179f)
                {
                    bone.limitType = VRCPhysBoneBase.LimitType.Angle;
                    bone.maxAngleX = limit;
                }
                var names = ((JArray)entry["colliders"]).Select(c => (string)c).Where(colliders.ContainsKey).ToList();
                bone.allowCollision = names.Count > 0 ? VRCPhysBoneBase.AdvancedBool.True : VRCPhysBoneBase.AdvancedBool.False;
                bone.colliders = names.Select(c => (VRCPhysBoneColliderBase)colliders[c]).ToList();
                bone.ignoreTransforms = ((JArray)entry["ignore"]).Select(c => (string)c).Where(bones.ContainsKey).Select(c => bones[c]).ToList();
                swaying.Add((bone, entry));
                swayCount++;
            }
            // Values that change along a chain. A chain ends where another one starts, so how deep each one goes
            // is only known now that all of them exist. The component reads a value of a bone at the time
            // depth / (deepest - 1) of its curve and a radius at depth / deepest (VRCPhysBoneBase.CalcBoneRatio,
            // CalcTransformRatio; an endpoint would count as one more depth, but none is set here).
            foreach (var (bone, entry) in swaying)
            {
                if (!ByDepth.Any(key => entry[key] is JArray)) continue;
                bone.InitTransforms(true);
                int deepest = bone.maxBoneChainIndex + (bone.endpointPosition != Vector3.zero ? 1 : 0);
                foreach (var key in ByDepth)
                {
                    // A radius belongs to a joint, the other values to the bone between two joints.
                    var listed = entry[key] as JArray;
                    int depths = key == "radius_by_depth" ? deepest + 1 : deepest;
                    if (listed != null && listed.Count != depths)
                        Warn("Sway " + (string)entry["root"] + ": " + key + " has " + listed.Count + " values, the chain has " + depths + " depths.");
                }
                bone.pullCurve = Spread(entry["pull_by_depth"], deepest - 1, ref bone.pull);
                bone.springCurve = Spread(entry["spring_by_depth"], deepest - 1, ref bone.spring);
                bone.immobileCurve = Spread(entry["immobile_by_depth"], deepest - 1, ref bone.immobile);
                bone.radiusCurve = Spread(entry["radius_by_depth"], deepest, ref bone.radius);
                if (entry["limit_by_depth"] is JArray)
                {
                    // 180 degrees at a depth limits nothing there (the solver only acts beyond the angle).
                    bone.limitType = VRCPhysBoneBase.LimitType.Angle;
                    bone.maxAngleXCurve = Spread(entry["limit_by_depth"], deepest - 1, ref bone.maxAngleX);
                }
            }

            // Menu: one switch per group, on by default.
            var label = (string)outfit["label"] ?? name;
            var menu = new GameObject("Menu");
            menu.transform.SetParent(prefabRoot.transform, false);
            menu.AddComponent<ModularAvatarMenuInstaller>();
            var top = menu.AddComponent<ModularAvatarMenuItem>();
            top.Control = new VRCExpressionsMenu.Control { name = label, type = VRCExpressionsMenu.Control.ControlType.SubMenu };
            top.MenuSource = SubmenuSource.Children;
            top.label = label;
            for (int g = 0; g < groups.Count; g++)
            {
                var item = new GameObject((string)groups[g]["label"]);
                item.transform.SetParent(menu.transform, false);
                var control = item.AddComponent<ModularAvatarMenuItem>();
                control.Control = new VRCExpressionsMenu.Control
                {
                    name = (string)groups[g]["label"],
                    type = VRCExpressionsMenu.Control.ControlType.Toggle,
                    value = 1,
                    parameter = new VRCExpressionsMenu.Control.Parameter { name = "" },
                };
                control.isDefault = true;
                control.isSaved = true;
                control.isSynced = true;
                control.automaticValue = true;
                // Off when the switch is off; the object itself stays on in the scene.
                var toggle = item.AddComponent<ModularAvatarObjectToggle>();
                toggle.Inverted = true;
                SetToggle(toggle, new[] { (groupObjects[g], prefabRoot.name + "/" + groupObjects[g].name) }, false);
                // While this group is on: body shapes it was fitted to (a heel height), and, only if the user
                // agreed to it, skin it covers completely is removed so that it cannot poke through.
                var changes = new List<ChangedShape>();
                foreach (JObject entry in groups[g]["set_shapes"] as JArray ?? new JArray())
                {
                    changes.Add(new ChangedShape
                    {
                        Object = new AvatarObjectReference { referencePath = (string)entry["mesh"] },
                        ShapeName = (string)entry["shape"], ChangeType = ShapeChangeType.Set, Value = (float)entry["value"],
                    });
                }
                foreach (JObject entry in groups[g]["shrink"] as JArray ?? new JArray())
                {
                    changes.Add(new ChangedShape
                    {
                        Object = new AvatarObjectReference { referencePath = (string)entry["mesh"] },
                        ShapeName = (string)entry["shape"], ChangeType = ShapeChangeType.Delete, Value = 100f,
                    });
                }
                if (changes.Count > 0)
                {
                    var shaper = new GameObject("Body shapes");
                    shaper.transform.SetParent(item.transform, false);
                    shaper.AddComponent<ModularAvatarShapeChanger>().Shapes = changes;
                }
                var hidden = ((JArray)groups[g]["hide_avatar"]).Select(p => (string)p).ToList();
                if (hidden.Count > 0)
                {
                    // While this group is on, the avatar's own version of it is off.
                    var replace = new GameObject("Replaces");
                    replace.transform.SetParent(item.transform, false);
                    var hide = replace.AddComponent<ModularAvatarObjectToggle>();
                    SetToggle(hide, hidden.Select(p => ((GameObject)null, p)).ToArray(), false);
                }
            }

            var prefabPath = root + "/" + Safe(name) + ".prefab";
            // The ground under this outfit's shoes: Modular Avatar moves the avatar so that it stands there.
            var foot = recipe["foot"] as JObject;
            if (foot != null && (bool?)foot["adjust_floor"] == true && foot["floor"] is JObject ground)
            {
                var floor = new GameObject("Floor (shoe soles)");
                floor.transform.SetParent(prefabRoot.transform, false);
                floor.transform.localPosition = new Vector3(0f, (float)ground["y"], 0f);
                floor.AddComponent<ModularAvatarFloorAdjuster>();
            }
            PrefabUtility.SaveAsPrefabAsset(prefabRoot, prefabPath);
            UnityEngine.Object.DestroyImmediate(prefabRoot);
            return new JObject
            {
                ["name"] = name, ["prefab"] = prefabPath, ["vertices"] = vertexTotal, ["triangles"] = triangleTotal,
                ["physbones"] = swayCount, ["colliders"] = colliders.Count, ["toggles"] = groups.Count,
            };
        }

        private static void SetToggle(ModularAvatarObjectToggle toggle, (GameObject target, string path)[] objects, bool active)
        {
            var serialized = new SerializedObject(toggle);
            var list = serialized.FindProperty("m_objects");
            list.arraySize = objects.Length;
            for (int i = 0; i < objects.Length; i++)
            {
                var element = list.GetArrayElementAtIndex(i);
                element.FindPropertyRelative("Active").boolValue = active;
                var reference = element.FindPropertyRelative("Object");
                reference.FindPropertyRelative("referencePath").stringValue = objects[i].path;
                reference.FindPropertyRelative("targetObject").objectReferenceValue = objects[i].target;
            }
            serialized.ApplyModifiedPropertiesWithoutUndo();
        }

        private static Material MaterialFor(string key, string kind, JObject job, JObject recipe, string root,
            Dictionary<string, string> textures, Dictionary<string, Material> materials)
        {
            if (string.IsNullOrEmpty(key)) key = "none";
            var cacheKey = key + "|" + (kind == "hair" ? "hair" : "cloth");
            Material material;
            if (materials.TryGetValue(cacheKey, out material)) return material;
            var info = recipe["materials"][key] as JObject ?? new JObject();
            var shader = Shader.Find("lilToon");
            if (shader == null) throw new Exception("The lilToon shader was not found in the builder project.");
            material = new Material(shader) { name = Safe(key) };
            var reference = job["reference"]?[kind == "hair" ? "hair" : "cloth"] as JObject;
            if (reference != null)
            {
                foreach (var pair in (JObject)reference["floats"])
                {
                    if (material.HasProperty(pair.Key)) material.SetFloat(pair.Key, (float)pair.Value);
                }
                foreach (var pair in (JObject)reference["colors"])
                {
                    if (material.HasProperty(pair.Key)) material.SetColor(pair.Key, C(pair.Value));
                }
                foreach (var pair in (JObject)reference["vectors"])
                {
                    if (material.HasProperty(pair.Key)) material.SetVector(pair.Key, C(pair.Value));
                }
            }
            var blend = (string)info["blend"] ?? "opaque";
            Texture light = Load(textures, (string)info["light"]);
            Texture dark = Load(textures, (string)info["dark"]);
            material.SetColor("_Color", Color.white);
            if (light != null)
            {
                material.SetTexture("_MainTex", light);
                material.SetTexture("_OutlineTex", light);
            }
            else
            {
                Warn("Material '" + key + "' has no baked texture; it will look plain white.");
            }
            if ((string)job["look"] == "game" && dark != null)
            {
                // The game's own shadow colour instead of the avatar's.
                material.SetTexture("_ShadowColorTex", dark);
                material.SetColor("_ShadowColor", Color.white);
                material.SetFloat("_ShadowMainStrength", 0f);
            }
            // The game draws clothes and hair two-sided, except for a lining drawn as a second copy of the mesh.
            var cull = (string)info["cull"] ?? "off";
            material.SetFloat("_Cull", cull == "front" ? 1f : cull == "back" ? 2f : 0f);
            bool outline = (blend == "opaque" || blend == "cutout") && cull != "front";
            if (reference != null && reference["outline"] != null) outline = outline && (bool)reference["outline"];
            var mode = blend == "opaque" ? RenderingMode.Opaque : blend == "cutout" ? RenderingMode.Cutout : RenderingMode.Transparent;
            lilToonInspector.SetupMaterialWithRenderingMode(material, mode, TransparentMode.Normal, outline, false, false, false);
            if (blend == "cutout") material.SetFloat("_Cutoff", 0.5f);
            int queueOffset = (int?)info["queue_offset"] ?? 0;
            if (queueOffset != 0) material.renderQueue = material.renderQueue + queueOffset;
            var path = root + "/Materials/" + Safe(key) + (kind == "hair" ? "" : "") + ".mat";
            path = AssetDatabase.GenerateUniqueAssetPath(path);
            AssetDatabase.CreateAsset(material, path);
            materials[cacheKey] = material;
            return material;
        }

        private static Texture Load(Dictionary<string, string> textures, string source)
        {
            string path;
            if (string.IsNullOrEmpty(source) || !textures.TryGetValue(source, out path)) return null;
            return AssetDatabase.LoadAssetAtPath<Texture>(path);
        }

        private static Bounds BoundsIn(Transform space, Bounds world, float margin)
        {
            var bounds = new Bounds(space.InverseTransformPoint(world.center), Vector3.zero);
            for (int i = 0; i < 8; i++)
            {
                var corner = world.center + Vector3.Scale(world.extents, new Vector3((i & 1) == 0 ? -1 : 1, (i & 2) == 0 ? -1 : 1, (i & 4) == 0 ? -1 : 1));
                bounds.Encapsulate(space.InverseTransformPoint(corner));
            }
            bounds.Expand(margin * 2);
            return bounds;
        }

        private static void Folder(string path)
        {
            if (AssetDatabase.IsValidFolder(path)) return;
            var parent = Path.GetDirectoryName(path).Replace('\\', '/');
            Folder(parent);
            AssetDatabase.CreateFolder(parent, Path.GetFileName(path));
        }

        private static string Safe(string name)
        {
            var invalid = Path.GetInvalidFileNameChars();
            var cleaned = new string(name.Select(c => invalid.Contains(c) || c == '.' || c == ' ' ? '_' : c).ToArray());
            return cleaned.Length == 0 ? "_" : cleaned;
        }

        private static readonly string[] ByDepth =
            { "pull_by_depth", "spring_by_depth", "immobile_by_depth", "radius_by_depth", "limit_by_depth" };

        // A sway value that changes along a chain, the way the component holds one: the largest value in the
        // field and a curve that scales it down, with a key at every time the component reads (depth / steps).
        // No curve when the depths share one value. Without a list the field stays as it is.
        private static AnimationCurve Spread(JToken list, int steps, ref float field)
        {
            var listed = list as JArray;
            if (listed == null || listed.Count == 0) return null;
            var values = new float[Mathf.Max(steps, 0) + 1];
            for (int i = 0; i < values.Length; i++) values[i] = (float)listed[Mathf.Min(i, listed.Count - 1)];
            float top = values.Max();
            field = top;
            if (top <= 0f || values.All(value => value == top)) return null;
            var keys = new Keyframe[values.Length];
            for (int i = 0; i < keys.Length; i++)
            {
                // Straight lines from key to key. Only the keys are read; this is for the eye in the Inspector.
                float before = i > 0 ? (values[i] - values[i - 1]) / top * steps : 0f;
                float after = i < keys.Length - 1 ? (values[i + 1] - values[i]) / top * steps : 0f;
                keys[i] = new Keyframe((float)i / (float)steps, values[i] / top, before, after);
            }
            return new AnimationCurve(keys);
        }

        private static void Warn(string message)
        {
            if (!Warnings.Contains(message)) Warnings.Add(message);
        }

        private static float[] Floats(string path)
        {
            var bytes = File.ReadAllBytes(path);
            var values = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, values, 0, values.Length * 4);
            return values;
        }

        private static int[] Ints(string path)
        {
            var bytes = File.ReadAllBytes(path);
            var values = new int[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, values, 0, values.Length * 4);
            return values;
        }

        private static Vector3 V3(JToken t) { return new Vector3((float)t[0], (float)t[1], (float)t[2]); }
        private static Quaternion Q(JToken t) { return new Quaternion((float)t[0], (float)t[1], (float)t[2], (float)t[3]); }
        private static Color C(JToken t) { return new Color((float)t[0], (float)t[1], (float)t[2], (float)t[3]); }
    }
}
