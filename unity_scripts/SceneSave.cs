// kk2vrc: looking at what differs between the open scene and its saved file, and saving the open scene under
// a new name (the saved file stays as it is).
#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.Linq;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace KK2VRC.Dev
{
    public static class SceneSave
    {
        private const string Temp = "Assets/_KK2VRC/Scenes/_saved_copy_for_diff.unity";

        // Opens a copy of the saved file beside the open scene and compares the objects: which exist on one side
        // only, and which differ in being on/off, their components, their place, their materials or blend shapes.
        public static JObject Diff(JObject request)
        {
            var active = SceneManager.GetActiveScene();
            if (AssetDatabase.LoadAssetAtPath<SceneAsset>(Temp) != null) AssetDatabase.DeleteAsset(Temp);
            if (!AssetDatabase.CopyAsset(active.path, Temp)) throw new Exception("Could not copy " + active.path);
            var saved = EditorSceneManager.OpenScene(Temp, OpenSceneMode.Additive);
            var result = new JObject { ["scene"] = active.path, ["dirty"] = active.isDirty };
            try
            {
                var open = Signature(active);
                var file = Signature(saved);
                int limit = (int?)request["limit"] ?? 40;
                result["objects_open"] = open.Count;
                result["objects_saved"] = file.Count;
                var onlyOpen = open.Keys.Where(k => !file.ContainsKey(k)).ToList();
                var onlySaved = file.Keys.Where(k => !open.ContainsKey(k)).ToList();
                var changed = open.Keys.Where(k => file.ContainsKey(k) && file[k] != open[k]).ToList();
                result["only_in_open_count"] = onlyOpen.Count;
                result["only_in_saved_count"] = onlySaved.Count;
                result["changed_count"] = changed.Count;
                result["only_in_open"] = new JArray(onlyOpen.Take(limit));
                result["only_in_saved"] = new JArray(onlySaved.Take(limit));
                result["changed"] = new JArray(changed.Take(limit).Select(k => k + "  ||  saved: " + file[k] + "  ||  open: " + open[k]));
            }
            finally
            {
                EditorSceneManager.CloseScene(saved, true);
                AssetDatabase.DeleteAsset(Temp);
            }
            return result;
        }

        public static JObject SaveAs(JObject request)
        {
            var active = SceneManager.GetActiveScene();
            string before = active.path;
            string target = (string)request["target"];
            if (AssetDatabase.LoadAssetAtPath<SceneAsset>(target) != null) throw new Exception("There already is a scene at " + target);
            bool ok = EditorSceneManager.SaveScene(active, target, false);
            active = SceneManager.GetActiveScene();
            return new JObject { ["saved"] = ok, ["before"] = before, ["now"] = active.path, ["dirty"] = active.isDirty };
        }

        private static Dictionary<string, string> Signature(Scene scene)
        {
            var all = new Dictionary<string, string>();
            foreach (var root in scene.GetRootGameObjects())
            {
                if ((root.hideFlags & HideFlags.DontSave) != 0) continue;
                Walk(root.transform, "", all);
            }
            return all;
        }

        private static void Walk(Transform t, string parent, Dictionary<string, string> all)
        {
            string path = parent + "/" + t.name;
            int n = 0;
            string key = path;
            while (all.ContainsKey(key)) key = path + "[" + (++n) + "]";
            var parts = new List<string> { t.gameObject.activeSelf ? "on" : "off" };
            parts.Add("p" + R(t.localPosition) + " r" + R(t.localEulerAngles) + " s" + R(t.localScale));
            foreach (var c in t.GetComponents<Component>())
            {
                if (c == null) { parts.Add("(missing script)"); continue; }
                if (c is Transform) continue;
                string text = c.GetType().Name;
                if (c is Behaviour b && !b.enabled) text += "(disabled)";
                if (c is Renderer r)
                {
                    if (!r.enabled) text += "(disabled)";
                    text += "[" + string.Join(",", r.sharedMaterials.Select(m => m != null ? m.name : "none")) + "]";
                }
                if (c is SkinnedMeshRenderer s && s.sharedMesh != null)
                {
                    var set = new List<string>();
                    for (int i = 0; i < s.sharedMesh.blendShapeCount; i++)
                    {
                        float w = s.GetBlendShapeWeight(i);
                        if (Mathf.Abs(w) > 0.01f) set.Add(s.sharedMesh.GetBlendShapeName(i) + "=" + w.ToString("0.#"));
                    }
                    text += "{" + string.Join(",", set) + "}";
                }
                parts.Add(text);
            }
            all[key] = string.Join(" ", parts);
            foreach (Transform child in t) Walk(child, key, all);
        }

        private static string R(Vector3 v)
        {
            return "(" + v.x.ToString("0.###") + "," + v.y.ToString("0.###") + "," + v.z.ToString("0.###") + ")";
        }
    }
}
#endif
