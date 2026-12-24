// kk2vrc: play-mode check. Enters play mode in this editor, lets the avatar's own PhysBones run, measures how
// far every swaying chain ends up from where it would hang with no physics, takes pictures, and leaves play
// mode again. Nothing is saved; play mode undoes every change made here.
#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEngine;
using VRC.Dynamics;

namespace KK2VRC.Dev
{
    [InitializeOnLoad]
    public static class PlayCheck
    {
        private const string Key = "KK2VRC.PlayCheck.Request";
        private const string DeadlineKey = "KK2VRC.PlayCheck.Deadline";

        private class Chain
        {
            public VRCPhysBoneBase bone;
            public string name;
            public bool outfit;
            public float length;
            public int[] leaves;
            public Vector3[] rigid;
            public Vector3[] offsetNow;          // tip offset from its rigid place, this frame
            public List<float> times = new List<float>();
            public List<float> offsets = new List<float>();   // largest tip offset per frame, while moving
            public float restlessPath;
            public float restlessTime;
            public Vector3[] offsetBefore;
            public JObject measures = new JObject();
        }

        private static JObject request;
        private static string output;
        private static Transform avatar;
        private static List<Chain> chains;
        private static int lastFrame = -1;
        private static int stage;
        private static float stageStart;
        private static Vector3 home;
        private static JObject result;
        private static JArray files;
        private static bool unpaused;

        static PlayCheck()
        {
            if (!string.IsNullOrEmpty(SessionState.GetString(Key, "")))
            {
                Hook();
            }
        }

        private static void Hook()
        {
            EditorApplication.update -= Step;
            EditorApplication.update += Step;
        }

        // Called by the bridge in edit mode. The answer only says where the result will appear.
        public static JObject Start(JObject incoming, out Action after)
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode)
            {
                throw new Exception("The editor is in play mode; leave it first.");
            }
            string folder = (string)incoming["output"];
            Directory.CreateDirectory(folder);
            string file = Path.Combine(folder, "play_check.json");
            if (File.Exists(file)) File.Delete(file);
            float limit = (float?)incoming["timeout_seconds"] ?? 240f;
            SessionState.SetString(Key, incoming.ToString());
            SessionState.SetString(DeadlineKey, (EditorApplication.timeSinceStartup + limit).ToString(System.Globalization.CultureInfo.InvariantCulture));
            Reset();
            after = () =>
            {
                Hook();
                EditorApplication.EnterPlaymode();
            };
            return new JObject { ["result"] = file };
        }

        private static void Reset()
        {
            request = null;
            avatar = null;
            chains = null;
            lastFrame = -1;
            stage = 0;
            result = null;
            files = null;
            unpaused = false;
        }

        private static void Step()
        {
            string stored = SessionState.GetString(Key, "");
            if (string.IsNullOrEmpty(stored))
            {
                EditorApplication.update -= Step;
                return;
            }
            try
            {
                if (request == null)
                {
                    request = JObject.Parse(stored);
                    output = (string)request["output"];
                }
                double deadline = double.Parse(SessionState.GetString(DeadlineKey, "0"), System.Globalization.CultureInfo.InvariantCulture);
                if (EditorApplication.timeSinceStartup > deadline)
                {
                    Finish("Timed out (stage " + stage + (EditorApplication.isPlaying ? ", playing" : ", play mode never started") + ")");
                    return;
                }
                if (!EditorApplication.isPlaying)
                {
                    return;
                }
                if (EditorApplication.isPaused)
                {
                    EditorApplication.isPaused = false;   // "Error Pause" would stop the clock for ever
                    unpaused = true;
                }
                if (Time.frameCount == lastFrame)
                {
                    return;
                }
                lastFrame = Time.frameCount;
                Advance();
            }
            catch (Exception error)
            {
                Finish(error.ToString());
            }
        }

        private static float Number(string name, float fallback)
        {
            return (float?)request[name] ?? fallback;
        }

        private static void Advance()
        {
            float now = Time.time;
            if (stage == 0)
            {
                if (avatar == null)
                {
                    var found = GameObject.Find((string)request["avatar"]);
                    if (found == null)
                    {
                        if (now > 20f) throw new Exception("No active object named " + request["avatar"] + " in play mode");
                        return;
                    }
                    avatar = found.transform;
                    stageStart = now;
                }
                // The avatar tools rebuild the avatar on the first frames; chains exist once the PhysBones have started.
                if (now - stageStart < 1.0f) return;
                Collect();
                if (chains.Count == 0)
                {
                    if (now - stageStart > 15f) throw new Exception("No running PhysBone found under the avatar");
                    return;
                }
                result = new JObject { ["avatar"] = avatar.name, ["scene"] = UnityEngine.SceneManagement.SceneManager.GetActiveScene().path };
                files = new JArray();
                home = avatar.position;
                stage = 1;
                stageStart = now;
                return;
            }

            Measure();
            float settle = Number("settle_seconds", 6f);
            float walk = Number("walk_seconds", 0.5f);
            float distance = Number("walk_metres", 0.6f);
            float after = Number("after_seconds", 3.5f);
            if (stage == 1)
            {
                float elapsed = now - stageStart;
                if (elapsed > settle - 1f)
                {
                    foreach (var chain in chains) Restless(chain);
                }
                if (elapsed < settle) return;
                foreach (var chain in chains) Record(chain, "settled");
                Shots("settled");
                foreach (var chain in chains) { chain.times.Clear(); chain.offsets.Clear(); }
                stage = (bool?)request["walk"] == false ? 4 : 2;
                stageStart = now;
                return;
            }
            if (stage == 2)
            {
                float t = Mathf.Clamp01((now - stageStart) / walk);
                avatar.position = home + avatar.forward * (distance * t);
                Track(now - stageStart - walk);
                if (t < 1f) return;
                stage = 3;
                return;
            }
            if (stage == 3)
            {
                float since = now - stageStart - walk;
                Track(since);
                if (!files.Any(f => ((string)f).Contains("after_stop")) && since > 0.12f) Shots("after_stop");
                if (since < after) return;
                foreach (var chain in chains) Walked(chain);
                Shots("end");
                stage = 4;
            }
            if (stage == 4)
            {
                Finish(null);
            }
        }

        // Every PhysBone that is running under the avatar.
        private static void Collect()
        {
            chains = new List<Chain>();
            string mark = (string)request["match"] ?? "KK_";
            foreach (var bone in avatar.GetComponentsInChildren<VRCPhysBoneBase>(false))
            {
                if (!bone.enabled || bone.bones == null || bone.bones.Count < 2) continue;
                var root = bone.GetRootTransform();
                var chain = new Chain { bone = bone, name = root.name };
                chain.outfit = root.name.Contains(mark) || bone.gameObject.name.Contains(mark);
                int count = bone.bones.Count;
                chain.rigid = new Vector3[count];
                Rigid(chain);
                var along = new float[count];
                var leaves = new List<int>();
                for (int i = 0; i < count; i++)
                {
                    var part = bone.bones[i];
                    if (part.parentIndex >= 0) along[i] = along[part.parentIndex] + Vector3.Distance(chain.rigid[i], chain.rigid[part.parentIndex]);
                    if (part.childCount == 0 && part.parentIndex >= 0) leaves.Add(i);
                    chain.length = Mathf.Max(chain.length, along[i]);
                }
                if (leaves.Count == 0 || chain.length < 1e-4f) continue;
                chain.leaves = leaves.ToArray();
                chain.offsetNow = new Vector3[chain.leaves.Length];
                chains.Add(chain);
            }
        }

        // Where each bone of the chain would be this frame with no physics: its rest pose carried by the root's parent.
        private static void Rigid(Chain chain)
        {
            var bone = chain.bone;
            var parent = bone.GetRootTransform().parent;
            var start = parent != null ? parent.localToWorldMatrix : Matrix4x4.identity;
            var matrices = new Matrix4x4[bone.bones.Count];
            for (int i = 0; i < matrices.Length; i++)
            {
                var part = bone.bones[i];
                var above = part.parentIndex >= 0 ? matrices[part.parentIndex] : start;
                matrices[i] = above * Matrix4x4.TRS(part.restPosition, part.restRotation, part.restScale);
                chain.rigid[i] = matrices[i].GetColumn(3);
            }
        }

        private static void Measure()
        {
            foreach (var chain in chains)
            {
                if (chain.bone == null) continue;
                Rigid(chain);
                for (int k = 0; k < chain.leaves.Length; k++)
                {
                    int i = chain.leaves[k];
                    var transform = chain.bone.bones[i].transform;
                    chain.offsetNow[k] = transform != null ? transform.position - chain.rigid[i] : Vector3.zero;
                }
            }
        }

        private static void Restless(Chain chain)
        {
            if (chain.offsetBefore != null)
            {
                float step = 0f;
                for (int k = 0; k < chain.leaves.Length; k++) step = Mathf.Max(step, (chain.offsetNow[k] - chain.offsetBefore[k]).magnitude);
                chain.restlessPath += step;
                chain.restlessTime += Time.deltaTime;
            }
            chain.offsetBefore = (Vector3[])chain.offsetNow.Clone();
        }

        private static void Track(float since)
        {
            foreach (var chain in chains)
            {
                chain.times.Add(since);
                chain.offsets.Add(chain.offsetNow.Max(o => o.magnitude));
            }
        }

        private static void Record(Chain chain, string label)
        {
            var bone = chain.bone;
            float tip = chain.offsetNow.Max(o => o.magnitude);
            float bend = 0f;
            for (int i = 0; i < bone.bones.Count; i++)
            {
                var part = bone.bones[i];
                if (part.parentIndex < 0 || part.transform == null) continue;
                var above = bone.bones[part.parentIndex];
                if (above.transform == null) continue;
                var real = part.transform.position - above.transform.position;
                var rest = chain.rigid[i] - chain.rigid[part.parentIndex];
                if (real.sqrMagnitude > 1e-10f && rest.sqrMagnitude > 1e-10f) bend = Mathf.Max(bend, Vector3.Angle(real, rest));
            }
            // The whole chain's direction against its rest direction: a flipped chain shows here.
            int last = chain.leaves[0];
            var rootPlace = bone.bones[0].transform != null ? bone.bones[0].transform.position : chain.rigid[0];
            var lastPlace = bone.bones[last].transform != null ? bone.bones[last].transform.position : chain.rigid[last];
            float turned = Vector3.Angle(lastPlace - rootPlace, chain.rigid[last] - chain.rigid[0]);
            chain.measures[label] = new JObject
            {
                ["tip_m"] = Math.Round(tip, 4), ["tip_share"] = Math.Round(tip / chain.length, 3),
                ["bend_deg"] = Math.Round(bend, 1), ["turned_deg"] = Math.Round(turned, 1),
                ["restless_m_s"] = Math.Round(chain.restlessTime > 0 ? chain.restlessPath / chain.restlessTime : 0f, 4),
            };
        }

        private static void Walked(Chain chain)
        {
            if (chain.offsets.Count == 0) return;
            float peak = chain.offsets.Max();
            float final = chain.offsets[chain.offsets.Count - 1];
            float band = Mathf.Max(0.01f, 0.1f * peak);
            float settled = 0f;
            for (int i = 0; i < chain.offsets.Count; i++)
            {
                if (chain.times[i] > 0f && Mathf.Abs(chain.offsets[i] - final) > band) settled = chain.times[i];
            }
            chain.measures["walk"] = new JObject
            {
                ["peak_m"] = Math.Round(peak, 4), ["end_m"] = Math.Round(final, 4), ["settle_s"] = Math.Round(settled, 2),
            };
        }

        private static void Shots(string label)
        {
            int size = (int?)request["size"] ?? 900;
            var animator = avatar.GetComponent<Animator>();
            var head = animator != null && animator.isHuman ? animator.GetBoneTransform(HumanBodyBones.Head) : null;
            float height = head != null ? head.position.y - avatar.position.y + 0.32f : 1.6f;
            var holder = new GameObject("kk2vrc camera");
            try
            {
                var camera = holder.AddComponent<Camera>();
                camera.enabled = false;
                camera.clearFlags = CameraClearFlags.SolidColor;
                camera.backgroundColor = new Color(0.32f, 0.34f, 0.38f);
                camera.orthographic = true;
                camera.nearClipPlane = 0.05f;
                camera.farClipPlane = 30f;
                float aspect = 0.95f;
                foreach (var view in new[] { "front:180", "back:0", "left:90", "right:270" })
                {
                    string name = view.Split(':')[0];
                    float yaw = float.Parse(view.Split(':')[1]);
                    var target = avatar.position + Vector3.up * (height * 0.5f);
                    // yaw 180 looks at the face: the camera stands in front of the avatar.
                    var direction = avatar.rotation * Quaternion.Euler(0f, yaw, 0f) * Vector3.back;
                    camera.transform.position = target + direction * 8f;
                    camera.transform.LookAt(target, Vector3.up);
                    camera.orthographicSize = height * 1.08f * 0.5f;
                    int wide = Mathf.RoundToInt(size * aspect);
                    var texture = new RenderTexture(wide, size, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
                    texture.antiAliasing = 4;
                    camera.targetTexture = texture;
                    camera.aspect = aspect;
                    camera.Render();
                    var previous = RenderTexture.active;
                    RenderTexture.active = texture;
                    var picture = new Texture2D(wide, size, TextureFormat.RGB24, false);
                    picture.ReadPixels(new Rect(0, 0, wide, size), 0, 0);
                    picture.Apply();
                    RenderTexture.active = previous;
                    camera.targetTexture = null;
                    string file = Path.Combine(output, label + "_" + name + ".png");
                    File.WriteAllBytes(file, picture.EncodeToPNG());
                    files.Add(file);
                    UnityEngine.Object.Destroy(picture);
                    texture.Release();
                    UnityEngine.Object.Destroy(texture);
                }
            }
            finally
            {
                UnityEngine.Object.Destroy(holder);
            }
        }

        private static JObject Settings(Chain chain)
        {
            var bone = chain.bone;
            var colliders = new JArray();
            foreach (var collider in bone.colliders)
            {
                if (collider != null) colliders.Add(collider.gameObject.name);
            }
            return new JObject
            {
                ["version"] = bone.version.ToString(), ["integration"] = bone.integrationType.ToString(),
                ["pull"] = bone.pull, ["pull_curve"] = bone.pullCurve != null && bone.pullCurve.length > 0,
                ["spring"] = bone.spring, ["stiffness"] = bone.stiffness,
                ["gravity"] = bone.gravity, ["gravity_falloff"] = bone.gravityFalloff,
                ["immobile_type"] = bone.immobileType.ToString(), ["immobile"] = bone.immobile,
                ["radius"] = bone.radius, ["radius_curve"] = bone.radiusCurve != null && bone.radiusCurve.length > 0,
                ["limit"] = bone.limitType.ToString(), ["max_angle"] = bone.maxAngleX,
                ["collision"] = bone.allowCollision.ToString(), ["colliders"] = colliders,
            };
        }

        private static void Finish(string error)
        {
            try
            {
                var answer = result ?? new JObject();
                answer["ok"] = error == null;
                if (error != null) answer["error"] = error;
                answer["files"] = files ?? new JArray();
                answer["unpaused"] = unpaused;
                answer["frame_seconds"] = Time.smoothDeltaTime;
                if (chains != null)
                {
                    var list = new JArray();
                    foreach (var chain in chains.OrderByDescending(c => c.outfit).ThenBy(c => c.name))
                    {
                        if (chain.bone == null) continue;
                        list.Add(new JObject
                        {
                            ["name"] = chain.name, ["holder"] = chain.bone.gameObject.name, ["outfit"] = chain.outfit,
                            ["bones"] = chain.bone.bones.Count, ["length_m"] = Math.Round(chain.length, 4),
                            ["settings"] = Settings(chain), ["measures"] = chain.measures,
                        });
                    }
                    answer["chains"] = list;
                }
                if (avatar != null)
                {
                    var shapes = new JArray();
                    foreach (var collider in avatar.GetComponentsInChildren<VRCPhysBoneColliderBase>(true))
                    {
                        var place = collider.transform.TransformPoint(collider.position);
                        shapes.Add(new JObject
                        {
                            ["name"] = collider.gameObject.name, ["shape"] = collider.shapeType.ToString(),
                            ["radius"] = collider.radius, ["height"] = collider.height, ["as_spheres"] = collider.bonesAsSpheres,
                            ["scale"] = collider.transform.lossyScale.x, ["active"] = collider.isActiveAndEnabled,
                            ["position"] = new JArray(Math.Round(place.x, 4), Math.Round(place.y, 4), Math.Round(place.z, 4)),
                        });
                    }
                    answer["colliders"] = shapes;
                }
                if (output != null)
                {
                    File.WriteAllText(Path.Combine(output, "play_check.json"), answer.ToString());
                }
            }
            catch (Exception second)
            {
                Debug.LogError("KK2VRC play check could not write its result: " + second);
            }
            finally
            {
                SessionState.EraseString(Key);
                SessionState.EraseString(DeadlineKey);
                EditorApplication.update -= Step;
                Reset();
                if (EditorApplication.isPlaying)
                {
                    EditorApplication.ExitPlaymode();
                }
            }
        }
    }
}
#endif
