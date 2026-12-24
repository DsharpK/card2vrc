// kk2vrc: a test scene. Copies a saved scene to a new file, opens the copy beside the open scene (which is
// not touched), takes outfits made by kk2vrc off the avatar in the copy, puts one outfit prefab on it the way
// dragging it onto the avatar does, saves the copy and writes down the hierarchy. Optionally the avatar of the
// copy is then built with Modular Avatar on a throw-away duplicate and photographed.
#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace KK2VRC.Dev
{
    public static class TestScene
    {
        public static JObject Run(JObject request)
        {
            var active = SceneManager.GetActiveScene();
            string source = (string)request["source"] ?? active.path;
            string target = (string)request["target"];
            string prefabPath = (string)request["prefab"];
            string avatarName = (string)request["avatar"];
            var result = new JObject { ["source"] = source, ["target"] = target };
            var asset = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
            if (asset == null) throw new Exception("No prefab at " + prefabPath);
            string folder = System.IO.Path.GetDirectoryName(target).Replace("\\", "/");
            if (!AssetDatabase.IsValidFolder(folder))
            {
                AssetDatabase.CreateFolder(System.IO.Path.GetDirectoryName(folder).Replace("\\", "/"), System.IO.Path.GetFileName(folder));
            }
            if (AssetDatabase.LoadAssetAtPath<SceneAsset>(target) != null) AssetDatabase.DeleteAsset(target);
            if (!AssetDatabase.CopyAsset(source, target)) throw new Exception("Could not copy " + source + " to " + target);
            var scene = EditorSceneManager.OpenScene(target, OpenSceneMode.Additive);
            try
            {
                var avatar = scene.GetRootGameObjects().SelectMany(r => r.GetComponentsInChildren<Transform>(true))
                    .FirstOrDefault(t => t.name == avatarName && t.gameObject.activeInHierarchy);
                if (avatar == null) throw new Exception("No active object named " + avatarName + " in " + target);
                var removed = new JArray();
                foreach (var child in avatar.Cast<Transform>().ToList())
                {
                    var from = PrefabUtility.GetCorrespondingObjectFromOriginalSource(child.gameObject);
                    string path = from != null ? AssetDatabase.GetAssetPath(from) : "";
                    if (path.StartsWith("Assets/_KK2VRC/"))
                    {
                        removed.Add(child.name);
                        UnityEngine.Object.DestroyImmediate(child.gameObject);
                    }
                }
                result["removed"] = removed;
                var instance = (GameObject)PrefabUtility.InstantiatePrefab(asset, scene);
                instance.transform.SetParent(avatar, false);
                EditorSceneManager.SaveScene(scene);
                result["avatar_children"] = new JArray(avatar.Cast<Transform>().Select(c => c.name + (c.gameObject.activeSelf ? "" : " (off)")));
                var text = new StringBuilder();
                Dump(instance.transform, 0, (int?)request["depth"] ?? 3, text);
                result["hierarchy"] = text.ToString();
                if (request["check"] is JObject check)
                {
                    check["gray_except"] = new JArray(instance.name);
                    result["check"] = CheckShots.Run(check, avatar.gameObject);
                }
            }
            finally
            {
                SceneManager.SetActiveScene(active);
                EditorSceneManager.CloseScene(scene, true);
            }
            result["active_scene"] = SceneManager.GetActiveScene().path;
            result["active_dirty"] = SceneManager.GetActiveScene().isDirty;
            return result;
        }

        private static void Dump(Transform node, int depth, int limit, StringBuilder text)
        {
            var parts = node.GetComponents<Component>().Where(c => c != null && !(c is Transform)).Select(c => c.GetType().Name).ToList();
            text.Append(new string(' ', depth * 2)).Append(node.name);
            if (!node.gameObject.activeSelf) text.Append(" (off)");
            if (parts.Count > 0) text.Append("  [").Append(string.Join(", ", parts)).Append("]");
            if (depth >= limit && node.childCount > 0)
            {
                text.Append("  … +").Append(node.GetComponentsInChildren<Transform>(true).Length - 1).Append(" below\n");
                return;
            }
            text.Append("\n");
            foreach (Transform child in node) Dump(child, depth + 1, limit, text);
        }
    }
}
#endif
