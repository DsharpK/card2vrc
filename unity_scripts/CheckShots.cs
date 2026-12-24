// kk2vrc: check pictures. Copies the avatar into a temporary preview scene (the open scene is not
// touched), optionally puts an outfit prefab on the copy, poses it, and renders it from several sides.
#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace KK2VRC.Dev
{
    public static class CheckShots
    {
        public static JObject Run(JObject request)
        {
            string output = (string)request["output"];
            int size = (int?)request["size"] ?? 1024;
            bool grayBody = (bool?)request["gray_body"] ?? true;
            var source = GameObject.Find((string)request["avatar"]);
            if (source == null)
            {
                throw new Exception("No active object named " + request["avatar"]);
            }
            Directory.CreateDirectory(output);

            var scene = EditorSceneManager.NewPreviewScene();
            var temporary = new List<UnityEngine.Object>();
            try
            {
                var clone = UnityEngine.Object.Instantiate(source);
                SceneManager.MoveGameObjectToScene(clone, scene);
                clone.transform.position = Vector3.zero;
                clone.transform.rotation = Quaternion.identity;

                foreach (var path in request["hide"] as JArray ?? new JArray())
                {
                    var hidden = clone.transform.Find((string)path);
                    if (hidden != null)
                    {
                        hidden.gameObject.SetActive(false);
                    }
                }
                foreach (var path in request["show"] as JArray ?? new JArray())
                {
                    var shown = clone.transform.Find((string)path);
                    if (shown != null)
                    {
                        shown.gameObject.SetActive(true);
                    }
                }

                if (grayBody)
                {
                    var gray = new Material(Shader.Find("Standard"));
                    gray.color = new Color(0.62f, 0.62f, 0.62f);
                    gray.SetFloat("_Glossiness", 0.1f);
                    temporary.Add(gray);
                    foreach (var renderer in clone.GetComponentsInChildren<Renderer>(true))
                    {
                        renderer.sharedMaterials = renderer.sharedMaterials.Select(m => gray).ToArray();
                    }
                }

                var report = new JObject();
                foreach (var entry in request["prefabs"] as JArray ?? new JArray())
                {
                    var asset = AssetDatabase.LoadAssetAtPath<GameObject>((string)entry);
                    if (asset == null)
                    {
                        throw new Exception("No prefab at " + entry);
                    }
                    // A plain copy, not a prefab instance: the bones of a prefab instance cannot be re-parented.
                    var outfit = UnityEngine.Object.Instantiate(asset);
                    outfit.name = asset.name;
                    SceneManager.MoveGameObjectToScene(outfit, scene);
                    outfit.transform.SetParent(clone.transform, false);
                    report[(string)entry] = Merge(outfit, clone, (string)request["armature"] ?? "Armature");
                }
                foreach (var path in request["hide_after"] as JArray ?? new JArray())
                {
                    var hidden = clone.transform.Find((string)path);
                    if (hidden != null)
                    {
                        hidden.gameObject.SetActive(false);
                    }
                }

                foreach (var name in request["hide_named"] as JArray ?? new JArray())
                {
                    foreach (var child in clone.GetComponentsInChildren<Transform>(true))
                    {
                        if (child.name == (string)name) child.gameObject.SetActive(false);
                    }
                }

                // "shapes": [ { "path": "Body all", "shape": "Toes_L", "value": 100 } ] stands in for what
                // Modular Avatar does with the outfit's shape changers at build time.
                foreach (JObject entry in request["shapes"] as JArray ?? new JArray())
                {
                    var target = clone.transform.Find((string)entry["path"]);
                    var skinned = target != null ? target.GetComponent<SkinnedMeshRenderer>() : null;
                    if (skinned == null || skinned.sharedMesh == null) continue;
                    int index = skinned.sharedMesh.GetBlendShapeIndex((string)entry["shape"]);
                    if (index >= 0) skinned.SetBlendShapeWeight(index, (float?)entry["value"] ?? 100f);
                }

                Pose(clone, source, request["pose"] as JArray);

                // Frame on the renderers that are showing.
                var bounds = new Bounds();
                bool any = false;
                foreach (var renderer in clone.GetComponentsInChildren<Renderer>(false))
                {
                    if (!renderer.enabled)
                    {
                        continue;
                    }
                    if (!any) { bounds = renderer.bounds; any = true; }
                    else { bounds.Encapsulate(renderer.bounds); }
                }
                float height = (float?)request["height"] ?? Mathf.Max(bounds.max.y, 1f);

                var lightObject = new GameObject("kk2vrc light");
                SceneManager.MoveGameObjectToScene(lightObject, scene);
                var light = lightObject.AddComponent<Light>();
                light.type = LightType.Directional;
                light.intensity = 1f;
                light.color = Color.white;

                var cameraObject = new GameObject("kk2vrc camera");
                SceneManager.MoveGameObjectToScene(cameraObject, scene);
                var camera = cameraObject.AddComponent<Camera>();
                camera.enabled = false;
                camera.scene = scene;
                camera.clearFlags = CameraClearFlags.SolidColor;
                camera.backgroundColor = new Color(0.32f, 0.34f, 0.38f);
                camera.orthographic = true;
                camera.nearClipPlane = 0.05f;
                camera.farClipPlane = 30f;

                var files = new JArray();
                foreach (JObject shot in request["shots"] as JArray ?? new JArray())
                {
                    float yaw = (float?)shot["yaw"] ?? 0f;
                    float pitch = (float?)shot["pitch"] ?? 0f;
                    float center = (float?)shot["center"] ?? 0.5f;   // fraction of the height
                    float span = (float?)shot["span"] ?? 1.08f;      // fraction of the height
                    float aspect = (float?)shot["aspect"] ?? 0.75f;  // width / height
                    float side = (float?)shot["side"] ?? 0f;         // metres to the avatar's left
                    var target = new Vector3(side, height * center, 0f);
                    var direction = Quaternion.Euler(pitch, yaw, 0f) * Vector3.forward;
                    camera.transform.position = target + direction * 8f;
                    camera.transform.LookAt(target, Vector3.up);
                    camera.orthographicSize = height * span * 0.5f;
                    light.transform.rotation = camera.transform.rotation * Quaternion.Euler(25f, -30f, 0f);

                    int pixelsHigh = size;
                    int pixelsWide = Mathf.RoundToInt(size * aspect);
                    var target2 = new RenderTexture(pixelsWide, pixelsHigh, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
                    target2.antiAliasing = 4;
                    camera.targetTexture = target2;
                    camera.aspect = aspect;
                    camera.Render();
                    var previous = RenderTexture.active;
                    RenderTexture.active = target2;
                    var picture = new Texture2D(pixelsWide, pixelsHigh, TextureFormat.RGB24, false);
                    picture.ReadPixels(new Rect(0, 0, pixelsWide, pixelsHigh), 0, 0);
                    picture.Apply();
                    RenderTexture.active = previous;
                    camera.targetTexture = null;
                    string file = Path.Combine(output, (string)shot["name"] + ".png");
                    File.WriteAllBytes(file, picture.EncodeToPNG());
                    files.Add(file);
                    UnityEngine.Object.DestroyImmediate(picture);
                    target2.Release();
                    UnityEngine.Object.DestroyImmediate(target2);
                }
                report["files"] = files;
                report["bounds_min"] = new JArray(bounds.min.x, bounds.min.y, bounds.min.z);
                report["bounds_max"] = new JArray(bounds.max.x, bounds.max.y, bounds.max.z);
                return report;
            }
            finally
            {
                EditorSceneManager.ClosePreviewScene(scene);
                foreach (var o in temporary)
                {
                    UnityEngine.Object.DestroyImmediate(o);
                }
            }
        }

        // What Modular Avatar's Merge Armature does at build time, done by hand for the picture: outfit
        // bones named like an avatar bone are replaced by it, the others move under the matching parent.
        private static JObject Merge(GameObject outfit, GameObject avatar, string armatureName)
        {
            var outfitArmature = outfit.transform.Find(armatureName);
            var avatarArmature = avatar.transform.Find(armatureName);
            if (outfitArmature == null || avatarArmature == null)
            {
                return new JObject { ["merged"] = 0, ["note"] = "no armature to merge" };
            }
            var map = new Dictionary<Transform, Transform>();
            var move = new List<KeyValuePair<Transform, Transform>>();
            map[outfitArmature] = avatarArmature;
            Match(outfitArmature, avatarArmature, map, move);
            foreach (var renderer in outfit.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                var bones = renderer.bones;
                for (int i = 0; i < bones.Length; i++)
                {
                    Transform mapped;
                    if (bones[i] != null && map.TryGetValue(bones[i], out mapped))
                    {
                        bones[i] = mapped;
                    }
                }
                renderer.bones = bones;
                Transform root;
                if (renderer.rootBone != null && map.TryGetValue(renderer.rootBone, out root))
                {
                    renderer.rootBone = root;
                }
            }
            foreach (var pair in move)
            {
                pair.Key.SetParent(pair.Value, true);
            }
            return new JObject { ["merged"] = map.Count, ["added"] = move.Count };
        }

        private static void Match(Transform outfitNode, Transform avatarNode, Dictionary<Transform, Transform> map, List<KeyValuePair<Transform, Transform>> move)
        {
            foreach (Transform child in outfitNode.Cast<Transform>().ToList())
            {
                Transform match = null;
                foreach (Transform candidate in avatarNode)
                {
                    if (candidate.name == child.name)
                    {
                        match = candidate;
                        break;
                    }
                }
                if (match != null)
                {
                    map[child] = match;
                    Match(child, match, map, move);
                }
                else
                {
                    move.Add(new KeyValuePair<Transform, Transform>(child, avatarNode));
                }
            }
        }

        // "pose": [ { "bone": "LeftUpperArm", "axis": [0,0,1], "angle": 60 }, ... ] with world axes.
        private static void Pose(GameObject clone, GameObject source, JArray pose)
        {
            if (pose == null || pose.Count == 0)
            {
                return;
            }
            var animator = source.GetComponent<Animator>();
            if (animator == null || animator.avatar == null || !animator.avatar.isHuman)
            {
                throw new Exception("The avatar is not humanoid, so it can't be posed");
            }
            var names = new Dictionary<string, string>();
            foreach (var bone in animator.avatar.humanDescription.human)
            {
                names[bone.humanName.Replace(" ", "")] = bone.boneName;
            }
            var all = clone.GetComponentsInChildren<Transform>(true);
            foreach (JObject entry in pose)
            {
                string boneName;
                if (!names.TryGetValue(((string)entry["bone"]).Replace(" ", ""), out boneName))
                {
                    continue;
                }
                var bone = all.FirstOrDefault(t => t.name == boneName);
                if (bone == null)
                {
                    continue;
                }
                var axis = (JArray)entry["axis"];
                bone.Rotate(new Vector3((float)axis[0], (float)axis[1], (float)axis[2]), (float)entry["angle"], Space.World);
            }
        }
    }
}
#endif
