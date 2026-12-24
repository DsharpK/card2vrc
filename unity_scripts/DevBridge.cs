// kk2vrc development bridge: runs requests dropped as files into Library/KK2VRC/requests and writes
// the answers to Library/KK2VRC/results. It lets the kk2vrc scripts ask this open editor to export the
// avatar profile, import a package or take check pictures. It does nothing while that folder is empty.
// Safe to delete: remove the Assets/_KK2VRC folder.
#if UNITY_EDITOR
using System;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEngine;

namespace KK2VRC.Dev
{
    [InitializeOnLoad]
    public static class DevBridge
    {
        private const string Requests = "Library/KK2VRC/requests";
        private const string Results = "Library/KK2VRC/results";
        private static double next;

        static DevBridge()
        {
            EditorApplication.update += Tick;
        }

        private static void Tick()
        {
            if (EditorApplication.timeSinceStartup < next)
            {
                return;
            }
            next = EditorApplication.timeSinceStartup + 0.5;
            if (EditorApplication.isCompiling || EditorApplication.isUpdating || !Directory.Exists(Requests))
            {
                return;
            }
            string file = Directory.GetFiles(Requests, "*.json").OrderBy(f => f).FirstOrDefault();
            if (file == null)
            {
                return;
            }
            string name = Path.GetFileName(file);
            JObject result;
            Action after = null;
            try
            {
                var request = JObject.Parse(File.ReadAllText(file));
                File.Delete(file);
                result = Handle(request, out after) ?? new JObject();
                result["ok"] = true;
            }
            catch (Exception e)
            {
                try { File.Delete(file); } catch (Exception) { }
                result = new JObject { ["ok"] = false, ["error"] = e.ToString() };
            }
            Directory.CreateDirectory(Results);
            File.WriteAllText(Path.Combine(Results, name), result.ToString());
            if (after != null)
            {
                after();
            }
        }

        private static JObject Handle(JObject request, out Action after)
        {
            after = null;
            string command = (string)request["command"];
            switch (command)
            {
                case "ping":
                    return new JObject
                    {
                        ["unity"] = Application.unityVersion,
                        ["scene"] = UnityEngine.SceneManagement.SceneManager.GetActiveScene().path,
                        ["scene_dirty"] = UnityEngine.SceneManagement.SceneManager.GetActiveScene().isDirty,
                        ["playing"] = EditorApplication.isPlaying,
                    };
                case "refresh":
                    after = () => AssetDatabase.Refresh();
                    return null;
                case "menu":
                    return new JObject { ["executed"] = EditorApplication.ExecuteMenuItem((string)request["path"]) };
                case "start_mcp":
                    return StartMcp();
                case "profile":
                    ProfileExporter.Export((string)request["avatar"], (string)request["output"]);
                    return null;
                case "import_package":
                    AssetDatabase.ImportPackage((string)request["path"], false);
                    return null;
                case "check":
                    return CheckShots.Run(request);
                case "play_check":
                    return PlayCheck.Start(request, out after);
                case "scene_info":
                {
                    var scenes = new JArray();
                    for (int i = 0; i < UnityEngine.SceneManagement.SceneManager.sceneCount; i++)
                    {
                        var scene = UnityEngine.SceneManagement.SceneManager.GetSceneAt(i);
                        var roots = scene.GetRootGameObjects();
                        scenes.Add(new JObject
                        {
                            ["path"] = scene.path, ["dirty"] = scene.isDirty,
                            ["roots"] = new JArray(roots.Select(r => r.name + " (" + r.GetComponentsInChildren<Transform>(true).Length + ")" + (r.hideFlags != HideFlags.None ? " hide=" + r.hideFlags : ""))),
                        });
                    }
                    return new JObject { ["scenes"] = scenes, ["undo"] = Undo.GetCurrentGroupName() };
                }
                case "test_scene":
                    return TestScene.Run(request);
                case "scene_diff":
                    return SceneSave.Diff(request);
                case "scene_save_as":
                    return SceneSave.SaveAs(request);
                default:
                    throw new Exception("Unknown command " + command);
            }
        }

        // Starts the mcp-unity server again after a script reload stopped it (it only restarts by itself
        // when its auto-start setting is on).
        private static JObject StartMcp()
        {
            var type = AppDomain.CurrentDomain.GetAssemblies()
                .Select(a => a.GetType("McpUnity.Unity.McpUnityServer"))
                .FirstOrDefault(t => t != null);
            if (type == null)
            {
                throw new Exception("The mcp-unity package is not loaded");
            }
            object server = type.GetProperty("Instance").GetValue(null, null);
            bool listening = (bool)type.GetProperty("IsListening").GetValue(server, null);
            if (!listening)
            {
                type.GetMethod("StartServer").Invoke(server, null);
            }
            return new JObject { ["was_listening"] = listening, ["listening"] = (bool)type.GetProperty("IsListening").GetValue(server, null) };
        }
    }
}
#endif
