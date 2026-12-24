// Sway check: puts built outfit prefabs into play mode, lets the VRChat SDK's own PhysBone code move them
// through a list of motions, and writes down where every chain bone was on every frame, with pictures.
// Runs in the builder project in batch mode. No -quit: play mode needs the editor loop, so this script ends
// Unity itself, on every path:
//   Unity -batchmode -projectPath <builder> -executeMethod KK2VRC.Builder.SwayCheck.Run -kk2vrcSway <job.json> -logFile <log>
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using VRC.Dynamics;
using VRC.SDK3.Dynamics.PhysBone.Components;

namespace KK2VRC.Builder
{
    [InitializeOnLoad]
    public static class SwayCheck
    {
        private const string JobKey = "KK2VRC.Sway.Job";
        private const string StageKey = "KK2VRC.Sway.Stage";
        private const string StartKey = "KK2VRC.Sway.Start";
        private const int Width = 6;   // numbers per bone and frame in the trace

        private static JObject job;
        private static JObject result;
        private static Session session;
        private static int nextPrefab, lastFrame = -1, waitTicks, cooldown, unpaused;
        private static bool prepared, finished;
        private static Shader plainShader;
        private static readonly List<string> MessageOrder = new List<string>();
        private static readonly Dictionary<string, int> MessageCount = new Dictionary<string, int>();

        static SwayCheck()
        {
            // Entering play mode loads the scripts anew; the job path kept in SessionState says a check is going on.
            if (string.IsNullOrEmpty(SessionState.GetString(JobKey, ""))) return;
            Application.logMessageReceived += OnLog;
            EditorApplication.update += Tick;
        }

        public static void Run()
        {
            string path = null;
            var args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
            {
                if (args[i] == "-kk2vrcSway") path = args[i + 1];
            }
            if (path == null)
            {
                Debug.LogError("KK2VRC: -kk2vrcSway <file> is missing.");
                EditorApplication.Exit(2);
                return;
            }
            SessionState.SetString(JobKey, path);
            SessionState.SetString(StageKey, "enter");
            SessionState.SetFloat(StartKey, (float)EditorApplication.timeSinceStartup);
            Application.logMessageReceived += OnLog;
            EditorApplication.update += Tick;
        }

        // Editor scripts cannot sit on objects as components, so the check is driven from the editor's own tick.
        private static void Tick()
        {
            if (finished) return;
            try
            {
                Step();
            }
            catch (Exception error)
            {
                Finish(error.ToString());
            }
        }

        private static void Step()
        {
            if (job == null)
            {
                job = JObject.Parse(File.ReadAllText(SessionState.GetString(JobKey, "")));
                result = new JObject { ["prefabs"] = new JArray() };
            }
            double waited = EditorApplication.timeSinceStartup - SessionState.GetFloat(StartKey, 0f);
            if (waited > ((double?)job["timeout"] ?? 600.0)) throw new Exception("The sway check did not finish in " + (int)waited + " s.");
            if (SessionState.GetString(StageKey, "") == "enter")
            {
                if (EditorApplication.isCompiling || EditorApplication.isUpdating) return;
                EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
                SessionState.SetString(StageKey, "play");
                EditorApplication.EnterPlaymode();
                return;
            }
            if (!EditorApplication.isPlaying) return;   // still on the way into play mode
            if (EditorApplication.isPaused)
            {
                // "Error Pause" of the console is the user's editor setting; an SDK error must not stop the check.
                EditorApplication.isPaused = false;
                unpaused++;
            }
            if (!prepared)
            {
                // The SDK makes the manager when play mode starts (AvatarDynamicsSetup.RuntimeInit).
                if (PhysBoneManager.Inst == null)
                {
                    if (++waitTicks > 600) throw new Exception("The SDK made no PhysBoneManager in play mode.");
                    return;
                }
                // Every frame is exactly one solver step long (PhysBoneManager.FRAME_TIME), however slow the PC is.
                Time.captureFramerate = (int?)job["frame_rate"] ?? 60;
                // Or the first pictures show the cyan stand-in shader.
                ShaderUtil.allowAsyncCompilation = false;
                RenderSettings.ambientMode = AmbientMode.Flat;
                RenderSettings.ambientLight = new Color(0.55f, 0.55f, 0.55f);
                prepared = true;
            }
            int frame = Time.frameCount;
            if (frame == lastFrame) return;
            int advanced = lastFrame < 0 ? 1 : frame - lastFrame;
            lastFrame = frame;
            // The bones are written by jobs; wait for those of the frame that just ran.
            VRCDynamicsScheduler.FinalizeJob();
            if (session == null)
            {
                if (cooldown > 0)
                {
                    cooldown--;
                    return;
                }
                var prefabs = (JArray)job["prefabs"];
                if (nextPrefab >= prefabs.Count)
                {
                    Finish(null);
                    return;
                }
                session = new Session(job, (JObject)prefabs[nextPrefab++]);
                return;
            }
            if (session.AfterFrame(advanced))
            {
                ((JArray)result["prefabs"]).Add(session.Close());
                session = null;
                cooldown = 3;   // frames for the manager to let go of the chains that were destroyed
            }
        }

        private static void Finish(string error)
        {
            finished = true;
            EditorApplication.update -= Tick;
            int code = error == null ? 0 : 1;
            try
            {
                if (error != null) Debug.LogError("KK2VRC sway: " + error);
                if (result == null) result = new JObject();
                result["state"] = error == null ? "succeeded" : "failed";
                if (error != null) result["error"] = error;
                result["unity"] = Application.unityVersion;
                result["unpaused"] = unpaused;
                var messages = new JArray();
                foreach (var key in MessageOrder)
                {
                    int split = key.IndexOf('|');
                    messages.Add(new JObject { ["type"] = key.Substring(0, split), ["text"] = key.Substring(split + 1), ["count"] = MessageCount[key] });
                }
                result["messages"] = messages;
                var path = job != null ? (string)job["result"] : null;
                if (path != null) File.WriteAllText(path, result.ToString());
            }
            catch (Exception failure)
            {
                Debug.LogError("KK2VRC sway: could not write the result: " + failure);
                code = 1;
            }
            SessionState.EraseString(JobKey);
            EditorApplication.Exit(code);
        }

        // Warnings and errors of the SDK (and anything else) while the check runs, each kind once with a count.
        private static void OnLog(string text, string stack, LogType type)
        {
            if (type == LogType.Log) return;
            string line = text.Split('\n')[0];
            if (line.Length > 300) line = line.Substring(0, 300);
            string key = type + "|" + line;
            int count;
            if (MessageCount.TryGetValue(key, out count))
            {
                MessageCount[key] = count + 1;
            }
            else if (MessageOrder.Count < 200)
            {
                MessageOrder.Add(key);
                MessageCount[key] = 1;
            }
        }

        // What the pictures are drawn with: the texture, lit from one side, both faces unless the material hides
        // one. The outfit's own lilToon materials need that package to be set up for the project they are drawn in.
        private const string PlainShader = @"Shader ""Hidden/KK2VRC/SwayPlain""
{
    Properties
    {
        _MainTex (""Texture"", 2D) = ""white"" {}
        _Color (""Colour"", Color) = (1,1,1,1)
        _Cutoff (""Cutoff"", Float) = 0.5
        _Cull (""Cull"", Float) = 0
    }
    SubShader
    {
        Tags { ""Queue"" = ""Geometry"" ""RenderType"" = ""Opaque"" }
        Pass
        {
            Tags { ""LightMode"" = ""ForwardBase"" }
            Cull [_Cull]
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include ""UnityCG.cginc""
            #include ""UnityLightingCommon.cginc""
            sampler2D _MainTex;
            float4 _MainTex_ST;
            fixed4 _Color;
            float _Cutoff;
            struct v2f { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; float3 normal : TEXCOORD1; };
            v2f vert(appdata_base v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = TRANSFORM_TEX(v.texcoord, _MainTex);
                o.normal = UnityObjectToWorldNormal(v.normal);
                return o;
            }
            fixed4 frag(v2f i, fixed facing : VFACE) : SV_Target
            {
                fixed4 c = tex2D(_MainTex, i.uv) * _Color;
                clip(c.a - _Cutoff);
                float3 n = normalize(i.normal) * (facing > 0 ? 1 : -1);
                float lit = 0.55 + 0.45 * saturate(dot(n, _WorldSpaceLightPos0.xyz) * 0.5 + 0.5);
                return fixed4(c.rgb * lit * _LightColor0.rgb, 1);
            }
            ENDCG
        }
    }
}";

        private class Chain
        {
            public VRCPhysBone component;
            public Transform parent;    // of the chain's root: what the chain would follow rigidly without physics
            public Transform[] bones;
            public int[] parents;
            public int[] tips;
            public Vector3[] rest;      // in the parent's frame, metres
            public int offset;          // of the first bone in a row of the trace
            public Quaternion parentRest = Quaternion.identity;
            public float[] turned;      // per step: how far the pose has turned the parent from how it was built

            // A point in the frame of the root's parent, in metres whatever the parent's scale.
            public Vector3 Local(Vector3 point)
            {
                return parent == null ? point : Quaternion.Inverse(parent.rotation) * (point - parent.position);
            }
        }

        private class Turn
        {
            public Transform bone;
            public Quaternion rest, frame;   // the bone's own rotation and its parent's world rotation, as built
            public string channel;
            public Vector3 axis;
            public float scale;
        }

        private class Snapshot
        {
            public int row;
            public float spread;
            public Vector3 avatar;
            public Vector3[] positions;
            public Quaternion[] rotations;
        }

        private class Session
        {
            private readonly JObject entry;
            private readonly float? job_rate;
            private readonly bool? jobCollision;
            private readonly string output;
            private readonly GameObject avatar, instance;
            private readonly Transform[] all;
            private readonly List<Chain> chains = new List<Chain>();
            private readonly List<Turn> turns = new List<Turn>();
            private readonly Dictionary<string, Vector3> moves = new Dictionary<string, Vector3>();
            private readonly Dictionary<string, float> value = new Dictionary<string, float>();
            private readonly Dictionary<string, float> from = new Dictionary<string, float>();
            private readonly Dictionary<string, float> to = new Dictionary<string, float>();
            private readonly List<JObject> steps;
            private readonly int[] first, last;
            private readonly float[] trace;
            private readonly int rows, columns;
            private readonly List<Snapshot> watched = new List<Snapshot>();
            private readonly JArray shots = new JArray();
            private readonly JArray colliderList = new JArray();
            private readonly JArray missing = new JArray();
            private readonly List<UnityEngine.Object> temporary = new List<UnityEngine.Object>();
            private readonly Camera camera;
            private readonly Light light;
            private readonly JArray views;
            private readonly int size;
            private readonly Vector3 focus;
            private readonly float frameWidth, frameHeight;
            private readonly double started;
            private int step, stepFrame, row;
            private float spread, stir;
            private int calm;
            private bool[] capped;
            private Vector3[] tipBefore;
            private readonly bool pictures;
            // A wait with "quiet" ends when no tip has moved faster than that for this many frames in a row.
            private const int CalmFrames = 20;
            private int frames, skipped, fixedFrames;
            private float deltaMin = float.MaxValue, deltaMax, executionsMin = float.MaxValue, executionsMax;
            private string timingNote;

            public Session(JObject job, JObject entry)
            {
                this.entry = entry;
                job_rate = (float?)job["frame_rate"];
                jobCollision = (bool?)job["collision"];
                started = EditorApplication.timeSinceStartup;
                var asset = AssetDatabase.LoadAssetAtPath<GameObject>((string)entry["asset"]);
                if (asset == null) throw new Exception("No prefab at " + (string)entry["asset"]);
                output = (string)entry["output"];
                Directory.CreateDirectory(output);

                // Stands in for the avatar: the top object of the scene is what PhysBones take as their scene root
                // (VRCPhysBoneBase.ReEstablishPhysBoneRoot; "World" immobility measures against it), and on the
                // real avatar the outfit's bones end up below the avatar root in the same way.
                avatar = new GameObject("Avatar");
                instance = UnityEngine.Object.Instantiate(asset, avatar.transform);
                instance.name = (string)entry["name"] ?? asset.name;
                all = instance.GetComponentsInChildren<Transform>(true);
                pictures = (bool?)entry["pictures"] ?? true;

                // An entry can be played without colliders next to the same prefab with them, to tell them apart.
                bool collision = (bool?)entry["collision"] ?? (bool?)job["collision"] ?? true;
                // Changes to try out on single chains before they are written into the recipe: by root name,
                // "scale" (pull, and for 1.0 chains gravity, times that: the same resting shape, a quicker answer)
                // and "collision": false.
                var tune = entry["tune"] as JObject;
                foreach (var component in instance.GetComponentsInChildren<VRCPhysBone>(true))
                {
                    var change = tune != null ? tune[component.GetRootTransform().name] as JObject : null;
                    if (change != null && change["scale"] != null)
                    {
                        float factor = (float)change["scale"];
                        component.pull = Mathf.Min(1f, component.pull * factor);
                        if (component.version == VRCPhysBoneBase.Version.Version_1_0)
                            component.gravity = Mathf.Clamp(component.gravity * factor, -1f, 1f);
                    }
                    if (!collision || (change != null && (bool?)change["collision"] == false))
                    {
                        // To tell what the colliders do to a chain from what its own settings do.
                        component.colliders.Clear();
                        component.allowCollision = VRCPhysBoneBase.AdvancedBool.False;
                    }
                    // The SDK's own walk down the chain, so that ignored bones and other chains are left out as
                    // they will be in the simulation. The manager does it again when it takes the chain.
                    component.InitTransforms(true);
                    var chain = new Chain { component = component, parent = component.GetRootTransform().parent, offset = columns };
                    chain.bones = component.bones.Select(b => b.transform).ToArray();
                    chain.parents = component.bones.Select(b => b.parentIndex).ToArray();
                    chain.tips = Enumerable.Range(0, chain.bones.Length).Where(i => !chain.parents.Contains(i)).ToArray();
                    chain.rest = chain.bones.Select(b => chain.Local(b.position)).ToArray();
                    if (chain.parent != null) chain.parentRest = chain.parent.rotation;
                    columns += chain.bones.Length;
                    chains.Add(chain);
                }

                foreach (var pair in (JObject)job["channels"])
                {
                    value[pair.Key] = 0f;
                    var channel = (JObject)pair.Value;
                    if (channel["move"] != null) moves[pair.Key] = V3(channel["move"]);
                    foreach (JObject turn in channel["turn"] as JArray ?? new JArray())
                    {
                        var bone = instance.transform.Find((string)turn["path"]);
                        if (bone == null)
                        {
                            // An outfit carries only the avatar bones it needs.
                            missing.Add((string)turn["path"]);
                            continue;
                        }
                        turns.Add(new Turn
                        {
                            bone = bone, rest = bone.localRotation, frame = bone.parent.rotation, channel = pair.Key,
                            axis = V3(turn["axis"]), scale = (float?)turn["scale"] ?? 1f,
                        });
                    }
                }

                steps = ((JArray)job["steps"]).Cast<JObject>().ToList();
                first = new int[steps.Count];
                last = new int[steps.Count];
                capped = new bool[steps.Count];
                rows = 1 + steps.Sum(MostFrames);
                foreach (var chain in chains) chain.turned = new float[steps.Count];
                trace = new float[rows * columns * Width];

                // The picture frame: the outfit as built, with room around it for what swings out.
                var bounds = new Bounds(new Vector3(0f, 0.75f, 0f), new Vector3(1.2f, 1.5f, 0.4f));
                bool any = false;
                var baked = new Mesh();
                foreach (var renderer in instance.GetComponentsInChildren<SkinnedMeshRenderer>(false))
                {
                    if (renderer.sharedMesh == null) continue;
                    // Bones moved between the frames of the game (the most swung-out moment is put back for its
                    // picture) must show in a picture taken right then.
                    renderer.forceMatrixRecalculationPerRender = true;
                    renderer.BakeMesh(baked, true);
                    var box = baked.bounds;
                    for (int i = 0; i < 8; i++)
                    {
                        var corner = box.center + Vector3.Scale(box.extents, new Vector3((i & 1) == 0 ? -1 : 1, (i & 2) == 0 ? -1 : 1, (i & 4) == 0 ? -1 : 1));
                        var point = renderer.transform.TransformPoint(corner);
                        if (!any) bounds = new Bounds(point, Vector3.zero);
                        else bounds.Encapsulate(point);
                        any = true;
                    }
                }
                UnityEngine.Object.Destroy(baked);
                focus = bounds.center;
                frameHeight = bounds.size.y * 1.1f + 0.1f;
                frameWidth = Mathf.Clamp(Mathf.Max(bounds.size.x, bounds.size.z) * 1.1f + 0.1f, frameHeight * 0.5f, frameHeight * 1.5f);

                var renders = (JObject)job["renders"];
                size = (int?)renders["size"] ?? 900;
                views = (JArray)renders["views"];
                var cameraObject = new GameObject("Sway camera");
                camera = cameraObject.AddComponent<Camera>();
                camera.enabled = false;   // only the pictures asked for
                camera.clearFlags = CameraClearFlags.SolidColor;
                camera.backgroundColor = new Color(0.5f, 0.5f, 0.5f);
                camera.orthographic = true;
                camera.orthographicSize = frameHeight * 0.5f;
                camera.nearClipPlane = 0.05f;
                camera.farClipPlane = 30f;
                var lightObject = new GameObject("Sway light");
                light = lightObject.AddComponent<Light>();
                light.type = LightType.Directional;
                light.intensity = 1f;
                light.color = Color.white;
                temporary.Add(cameraObject);
                temporary.Add(lightObject);
                if ((bool?)renders["own_materials"] != true) PlainMaterials();
                if (collision && ((bool?)renders["colliders"] ?? true)) ShowColliders();

                Record(0);
                var firstShot = (string)renders["first"];
                if (firstShot != null && pictures) Shot(firstShot, 0);
                StartStep();
                Pose(1f / Frames(steps[0]));
            }

            // One frame of the game has run with the pose set before it. True when the last step is done.
            public bool AfterFrame(int advanced)
            {
                row++;
                Record(row);
                Timing(advanced);
                var current = steps[step];
                if (stepFrame == 0) first[step] = row;
                if ((bool?)current["watch"] == true && stepFrame < 240) watched.Add(Take(row));
                stepFrame++;
                bool over = stepFrame >= Frames(current);
                if (over && current["quiet"] != null)
                {
                    // Hold the wait until every chain is at rest, or the longest wait allowed is over.
                    calm = stir * ((float?)job_rate ?? 60f) < (float)current["quiet"] ? calm + 1 : 0;
                    if (calm < CalmFrames)
                    {
                        if (stepFrame < MostFrames(current)) over = false;
                        else capped[step] = true;
                    }
                }
                if (over)
                {
                    last[step] = row;
                    foreach (var chain in chains)
                    {
                        if (chain.parent != null) chain.turned[step] = Quaternion.Angle(chain.parentRest, chain.parent.rotation);
                    }
                    if (current["shot"] != null && pictures) Shot((string)current["shot"], row);
                    if (current["peak_shot"] != null && pictures) PeakShot((string)current["peak_shot"]);
                    // The watched frames of a motion are kept for the wait after it, which takes the picture.
                    bool goesOn = step + 1 < steps.Count && (bool?)steps[step + 1]["watch"] == true && current["peak_shot"] == null;
                    if (!goesOn) watched.Clear();
                    step++;
                    stepFrame = 0;
                    if (step >= steps.Count) return true;
                    StartStep();
                }
                Pose(Mathf.Min(1f, (stepFrame + 1f) / Frames(steps[step])));
                return false;
            }

            public JObject Close()
            {
                int used = row + 1;   // waits that ended early leave the rest of the room unused
                var bytes = new byte[used * columns * Width * 4];
                Buffer.BlockCopy(trace, 0, bytes, 0, bytes.Length);
                string tracePath = Path.Combine(output, "trace.f32");
                File.WriteAllBytes(tracePath, bytes);
                double seconds = EditorApplication.timeSinceStartup - started;
                Debug.Log(string.Format("KK2VRC sway: {0}: {1} chains, {2} bones, {3} frames in {4:F1} s; frame time {5:F6}..{6:F6} s; "
                    + "solver steps per frame {7}..{8}; frames missed {9}; frames on fixed time {10}",
                    instance.name, chains.Count, columns, frames, seconds, deltaMin, deltaMax, executionsMin, executionsMax, skipped, fixedFrames));

                var stepList = new JArray();
                for (int i = 0; i < steps.Count; i++)
                {
                    stepList.Add(new JObject { ["name"] = (string)steps[i]["name"], ["first"] = first[i], ["last"] = last[i], ["capped"] = capped[i] });
                }
                var chainList = new JArray();
                foreach (var chain in chains)
                {
                    var c = chain.component;
                    var root = c.GetRootTransform();
                    var curves = new[]
                    {
                        ("pull", c.pullCurve), ("spring", c.springCurve), ("stiffness", c.stiffnessCurve), ("gravity", c.gravityCurve),
                        ("gravity_falloff", c.gravityFalloffCurve), ("immobile", c.immobileCurve), ("radius", c.radiusCurve), ("limit", c.maxAngleXCurve),
                    };
                    chainList.Add(new JObject
                    {
                        ["name"] = root.name,
                        ["parent"] = chain.parent != null ? chain.parent.name : null,
                        ["enabled"] = c.isActiveAndEnabled,
                        ["version"] = c.version == VRCPhysBoneBase.Version.Version_1_0 ? "1.0" : "1.1",
                        ["integration"] = c.integrationType.ToString(),
                        ["pull"] = c.pull, ["spring"] = c.spring, ["stiffness"] = c.stiffness,
                        ["gravity"] = c.gravity, ["gravity_falloff"] = c.gravityFalloff,
                        ["immobile_type"] = c.immobileType.ToString(), ["immobile"] = c.immobile,
                        ["radius"] = c.radius,
                        ["limit_type"] = c.limitType.ToString(), ["limit"] = c.limitType == VRCPhysBoneBase.LimitType.None ? 0f : c.maxAngleX,
                        ["multi_child"] = c.multiChildType.ToString(),
                        ["endpoint"] = new JArray(c.endpointPosition.x, c.endpointPosition.y, c.endpointPosition.z),
                        ["curves"] = new JArray(curves.Where(p => p.Item2 != null && p.Item2.length > 0).Select(p => p.Item1)),
                        ["allow_collision"] = c.allowCollision.ToString(),
                        ["collider_count"] = c.colliders.Count(x => x != null),
                        ["colliders"] = new JArray(c.colliders.Where(x => x != null).Select(x => x.name)),
                        ["offset"] = chain.offset,
                        ["bones"] = new JArray(chain.bones.Select(b => b.name)),
                        ["parents"] = new JArray(chain.parents),
                        ["parent_turn"] = new JArray(chain.turned),
                    });
                }
                var report = new JObject
                {
                    ["asset"] = (string)entry["asset"], ["name"] = instance.name, ["output"] = output,
                    ["trace"] = tracePath, ["rows"] = used, ["columns"] = columns, ["width"] = Width,
                    ["collision"] = (bool?)entry["collision"] ?? (bool?)jobCollision ?? true, ["twin_of"] = (string)entry["twin_of"],
                    ["frame"] = new JArray(frameWidth, frameHeight),
                    ["steps"] = stepList, ["shots"] = shots, ["chains"] = chainList, ["colliders"] = colliderList,
                    ["missing_bones"] = missing,
                    ["timing"] = new JObject
                    {
                        ["frames"] = frames, ["seconds"] = seconds, ["frames_per_second"] = frames / Math.Max(seconds, 1e-6),
                        ["frame_time_min"] = deltaMin, ["frame_time_max"] = deltaMax,
                        ["executions_min"] = executionsMin, ["executions_max"] = executionsMax,
                        ["missed_frames"] = skipped, ["fixed_time_frames"] = fixedFrames, ["note"] = timingNote,
                    },
                };
                UnityEngine.Object.Destroy(avatar);
                foreach (var item in temporary) UnityEngine.Object.Destroy(item);
                return report;
            }

            private static int MostFrames(JObject item)
            {
                return Math.Max(Frames(item), (int?)item["max_frames"] ?? 0);
            }

            private static int Frames(JObject item)
            {
                return Math.Max(1, (int?)item["frames"] ?? 1);
            }

            private void StartStep()
            {
                var set = steps[step]["set"] as JObject;
                calm = 0;
                foreach (var key in value.Keys.ToList())
                {
                    from[key] = value[key];
                    to[key] = set != null && set[key] != null ? (float)set[key] : value[key];
                }
            }

            // The pose for the coming frame. Every turn is about an axis of the avatar as built, applied to the bone
            // itself, so a turn of the spine carries the lowered arms along.
            private void Pose(float share)
            {
                foreach (var key in value.Keys.ToList()) value[key] = Mathf.Lerp(from[key], to[key], share);
                foreach (var group in turns.GroupBy(t => t.bone))
                {
                    var head = group.First();
                    var spin = Quaternion.identity;
                    foreach (var turn in group) spin = Quaternion.AngleAxis(value[turn.channel] * turn.scale, turn.axis) * spin;
                    group.Key.localRotation = Quaternion.Inverse(head.frame) * spin * head.frame * head.rest;
                }
                var place = Vector3.zero;
                foreach (var pair in moves) place += pair.Value * value[pair.Key];
                avatar.transform.position = place;
            }

            private void Record(int at)
            {
                spread = 0f;
                stir = 0f;
                int tipIndex = 0;
                if (tipBefore == null) tipBefore = new Vector3[chains.Sum(c => c.tips.Length)];
                var origin = avatar.transform.position;
                var turned = Quaternion.Inverse(avatar.transform.rotation);
                foreach (var chain in chains)
                {
                    int index = (at * columns + chain.offset) * Width;
                    for (int i = 0; i < chain.bones.Length; i++)
                    {
                        var world = chain.bones[i].position;
                        var local = chain.Local(world);
                        var body = turned * (world - origin);
                        trace[index++] = local.x;
                        trace[index++] = local.y;
                        trace[index++] = local.z;
                        trace[index++] = body.x;
                        trace[index++] = body.y;
                        trace[index++] = body.z;
                    }
                    float far = 0f;
                    foreach (int tip in chain.tips)
                    {
                        var place = chain.Local(chain.bones[tip].position);
                        far = Mathf.Max(far, (place - chain.rest[tip]).magnitude);
                        if (at > 0) stir = Mathf.Max(stir, (place - tipBefore[tipIndex]).magnitude);
                        tipBefore[tipIndex++] = place;
                    }
                    spread += far;
                }
            }

            private void Timing(int advanced)
            {
                frames++;
                skipped += advanced - 1;
                deltaMin = Mathf.Min(deltaMin, Time.deltaTime);
                deltaMax = Mathf.Max(deltaMax, Time.deltaTime);
                if (timingNote != null) return;
                try
                {
                    // How many solver steps the manager ran for this frame (PhysBoneManager.ChainRoot.executions).
                    // The fields are private to the SDK, hence by name.
                    object buffer = typeof(PhysBoneManager).GetField("rootBuffer", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(PhysBoneManager.Inst);
                    object roots = buffer.GetType().GetField("roots").GetValue(buffer);
                    object array = roots.GetType().GetMethod("AsArray", Type.EmptyTypes).Invoke(roots, null);
                    int length = (int)array.GetType().GetProperty("Length").GetValue(array);
                    var item = array.GetType().GetProperty("Item");
                    for (int i = 0; i < length; i++)
                    {
                        object root = item.GetValue(array, new object[] { i });
                        var type = root.GetType();
                        if (!(bool)type.GetField("isUsed").GetValue(root)) continue;
                        float executions = (float)type.GetField("executions").GetValue(root);
                        executionsMin = Mathf.Min(executionsMin, executions);
                        executionsMax = Mathf.Max(executionsMax, executions);
                        if ((bool)type.GetField("useFixedTime").GetValue(root)) fixedFrames++;
                    }
                }
                catch (Exception error)
                {
                    timingNote = "solver steps per frame could not be read: " + error.Message;
                }
            }

            private Snapshot Take(int at)
            {
                return new Snapshot
                {
                    row = at, spread = spread, avatar = avatar.transform.position,
                    positions = all.Select(t => t.localPosition).ToArray(), rotations = all.Select(t => t.localRotation).ToArray(),
                };
            }

            private void Put(Snapshot snapshot)
            {
                avatar.transform.position = snapshot.avatar;
                for (int i = 0; i < all.Length; i++) all[i].SetLocalPositionAndRotation(snapshot.positions[i], snapshot.rotations[i]);
            }

            // A picture of the watched frame on which the chains were furthest from where they would be without
            // physics. Between two frames the bones are put as they were then, and back; the solver keeps its own
            // state and reads the same numbers again, so the simulation does not notice.
            private void PeakShot(string name)
            {
                if (watched.Count == 0) return;
                var best = watched.OrderByDescending(s => s.spread).First();
                var now = Take(row);
                Put(best);
                Shot(name, best.row);
                Put(now);
                watched.Clear();
            }

            private void Shot(string name, int at)
            {
                int high = size, wide = Mathf.RoundToInt(size * frameWidth / frameHeight);
                var files = new JObject();
                foreach (JObject view in views)
                {
                    // yaw 0 looks at the front of the avatar, 180 at its back, 270 at its left side.
                    var target = avatar.transform.position + focus;
                    var direction = Quaternion.Euler(0f, (float?)view["yaw"] ?? 0f, 0f) * Vector3.forward;
                    camera.transform.position = target + direction * 8f;
                    camera.transform.LookAt(target, Vector3.up);
                    light.transform.rotation = camera.transform.rotation * Quaternion.Euler(25f, -30f, 0f);
                    var texture = new RenderTexture(wide, high, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
                    texture.antiAliasing = 4;
                    camera.targetTexture = texture;
                    camera.aspect = (float)wide / high;
                    camera.Render();
                    var previous = RenderTexture.active;
                    RenderTexture.active = texture;
                    var picture = new Texture2D(wide, high, TextureFormat.RGB24, false);
                    picture.ReadPixels(new Rect(0, 0, wide, high), 0, 0);
                    picture.Apply();
                    RenderTexture.active = previous;
                    camera.targetTexture = null;
                    string file = Path.Combine(output, name + "_" + (string)view["name"] + ".png");
                    File.WriteAllBytes(file, picture.EncodeToPNG());
                    files[(string)view["name"]] = file;
                    UnityEngine.Object.Destroy(picture);
                    texture.Release();
                    UnityEngine.Object.Destroy(texture);
                }
                shots.Add(new JObject { ["name"] = name, ["row"] = at, ["files"] = files });
            }

            private void PlainMaterials()
            {
                if (plainShader == null) plainShader = ShaderUtil.CreateShaderAsset(PlainShader);
                var plain = new Dictionary<Material, Material>();
                foreach (var renderer in instance.GetComponentsInChildren<Renderer>(true))
                {
                    var materials = renderer.sharedMaterials;
                    for (int i = 0; i < materials.Length; i++)
                    {
                        var own = materials[i];
                        if (own == null) continue;
                        Material material;
                        if (!plain.TryGetValue(own, out material))
                        {
                            material = new Material(plainShader) { name = own.name };
                            if (own.HasProperty("_MainTex")) material.mainTexture = own.GetTexture("_MainTex");
                            if (own.HasProperty("_Color")) material.color = own.GetColor("_Color");
                            // Opaque materials keep every pixel; see-through ones are cut where they are thinnest.
                            material.SetFloat("_Cutoff", own.renderQueue < 2450 ? 0f : own.renderQueue < 3000 ? 0.5f : 0.25f);
                            material.SetFloat("_Cull", own.HasProperty("_Cull") ? own.GetFloat("_Cull") : 2f);
                            plain[own] = material;
                            temporary.Add(material);
                        }
                        materials[i] = material;
                    }
                    renderer.sharedMaterials = materials;
                }
            }

            // Every collider as a see-through shape drawn over the outfit, to see what pushes a chain aside.
            private void ShowColliders()
            {
                var shader = Shader.Find("Hidden/Internal-Colored");
                if (shader == null) return;
                var material = new Material(shader);
                material.SetInt("_SrcBlend", (int)BlendMode.SrcAlpha);
                material.SetInt("_DstBlend", (int)BlendMode.OneMinusSrcAlpha);
                material.SetInt("_Cull", (int)CullMode.Back);
                material.SetInt("_ZWrite", 0);
                material.SetInt("_ZTest", (int)CompareFunction.Always);
                material.renderQueue = 4000;
                temporary.Add(material);
                int index = 0;
                foreach (var collider in instance.GetComponentsInChildren<VRCPhysBoneCollider>(false))
                {
                    var place = collider.GetRootTransform();
                    bool capsule = collider.shapeType == VRCPhysBoneColliderBase.ShapeType.Capsule && collider.height > collider.radius * 2f;
                    var entryColour = Color.HSVToRGB((index++ * 0.618034f) % 1f, 0.8f, 1f);
                    // A sphere of many metres is a floor or a wall; it would tint the whole picture.
                    bool huge = collider.radius > 5f;
                    if (huge) entryColour = new Color(0.85f, 0.85f, 0.85f);
                    colliderList.Add(new JObject
                    {
                        ["name"] = collider.name, ["parent"] = place.parent != null ? place.parent.name : null,
                        ["shape"] = collider.shapeType == VRCPhysBoneColliderBase.ShapeType.Plane ? "plane" : capsule ? "capsule" : "sphere",
                        ["radius"] = collider.radius, ["height"] = capsule ? collider.height : 0f, ["inside"] = collider.insideBounds,
                        ["colour"] = new JArray(entryColour.r, entryColour.g, entryColour.b),
                    });
                    if (collider.shapeType == VRCPhysBoneColliderBase.ShapeType.Plane) continue;
                    entryColour.a = huge ? 0.15f : 0.3f;
                    var mesh = CapsuleMesh(collider.radius, capsule ? collider.height : 0f, entryColour);
                    var shape = new GameObject("Sway collider");
                    shape.transform.SetParent(place, false);
                    shape.transform.localPosition = collider.position;
                    shape.transform.localRotation = collider.rotation;
                    // The SDK sizes a collider by the largest of the three scales.
                    var scale = place.lossyScale;
                    float largest = Mathf.Max(scale.x, Mathf.Max(scale.y, scale.z));
                    shape.transform.localScale = new Vector3(largest / scale.x, largest / scale.y, largest / scale.z);
                    shape.AddComponent<MeshFilter>().sharedMesh = mesh;
                    var renderer = shape.AddComponent<MeshRenderer>();
                    renderer.sharedMaterial = material;
                    renderer.shadowCastingMode = ShadowCastingMode.Off;
                    renderer.receiveShadows = false;
                    temporary.Add(mesh);
                }
            }

            // A capsule along Y around the origin, "height" from tip to tip as the SDK counts it; a sphere when
            // the height is zero. Shaded by the colours of its points: lighter on top.
            private static Mesh CapsuleMesh(float radius, float height, Color colour)
            {
                float half = Mathf.Max(0f, height * 0.5f - radius);
                // Round to half a millimetre: a floor made of a sphere of 90 m needs that many faces.
                int around = Mathf.Clamp(Mathf.CeilToInt(Mathf.PI / Mathf.Acos(1f - Mathf.Min(0.5f, 0.0005f / radius))), 24, 720);
                int up = Mathf.Max(6, around / 4);
                int rings = 2 * (up + 1);
                var vertices = new List<Vector3>(rings * (around + 1));
                var colours = new List<Color>(rings * (around + 1));
                for (int r = 0; r < rings; r++)
                {
                    bool top = r > up;
                    float latitude = (top ? r - up - 1 : r - up) * (Mathf.PI * 0.5f / up);
                    float y = Mathf.Sin(latitude), flat = Mathf.Cos(latitude);
                    for (int a = 0; a <= around; a++)
                    {
                        float turn = a * 2f * Mathf.PI / around;
                        var normal = new Vector3(flat * Mathf.Cos(turn), y, flat * Mathf.Sin(turn));
                        vertices.Add(normal * radius + Vector3.up * (top ? half : -half));
                        float shade = 0.6f + 0.4f * normal.y;
                        colours.Add(new Color(colour.r * shade, colour.g * shade, colour.b * shade, colour.a));
                    }
                }
                var triangles = new List<int>((rings - 1) * around * 6);
                int line = around + 1;
                for (int r = 0; r + 1 < rings; r++)
                {
                    for (int a = 0; a < around; a++)
                    {
                        int i = r * line + a;
                        triangles.Add(i); triangles.Add(i + line); triangles.Add(i + line + 1);
                        triangles.Add(i); triangles.Add(i + line + 1); triangles.Add(i + 1);
                    }
                }
                var mesh = new Mesh { name = "Sway collider" };
                if (vertices.Count > 65535) mesh.indexFormat = IndexFormat.UInt32;
                mesh.SetVertices(vertices);
                mesh.SetColors(colours);
                mesh.SetTriangles(triangles, 0);
                mesh.RecalculateBounds();
                return mesh;
            }

            private static Vector3 V3(JToken t) { return new Vector3((float)t[0], (float)t[1], (float)t[2]); }
        }
    }
}
