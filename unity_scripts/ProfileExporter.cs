// kk2vrc: writes an "avatar profile" for the kk2vrc tool: the avatar's skeleton, humanoid mapping,
// meshes (rest and as currently shaped), materials' settings and PhysBone components.
// Read-only: it changes nothing in the scene or the project. Output goes to the folder named in
// Library/KK2VRC/profile_request.json  { "avatar": "<root object name>", "output": "<folder>" }.
#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEngine;

namespace KK2VRC.Dev
{
    public static class ProfileExporter
    {
        private const string RequestPath = "Library/KK2VRC/profile_request.json";

        [MenuItem("Tools/KK2VRC/Export Avatar Profile")]
        public static void ExportFromRequestFile()
        {
            try
            {
                var request = JObject.Parse(File.ReadAllText(RequestPath));
                Export((string)request["avatar"], (string)request["output"]);
                Debug.Log("[KK2VRC] Avatar profile written to " + request["output"]);
            }
            catch (Exception e)
            {
                Debug.LogError("[KK2VRC] Profile export failed: " + e);
            }
        }

        public static void Export(string avatar, string output)
        {
            Directory.CreateDirectory(output);
            var root = GameObject.Find(avatar);
            if (root == null)
            {
                throw new Exception("No active object named " + avatar);
            }
            Run(root, output);
        }

        private static void Run(GameObject root, string output)
        {
            var profile = new JObject
            {
                ["avatar"] = root.name,
                ["unity"] = Application.unityVersion,
                ["scene"] = root.scene.path,
                ["space"] = "unity, relative to the avatar root",
            };
            Matrix4x4 toRoot = root.transform.worldToLocalMatrix;

            // Every transform under the root, parents before children.
            var transforms = root.GetComponentsInChildren<Transform>(true).ToList();
            var index = new Dictionary<Transform, int>();
            for (int i = 0; i < transforms.Count; i++)
            {
                index[transforms[i]] = i;
            }
            var nodes = new JArray();
            var components = new JArray();
            foreach (var t in transforms)
            {
                var types = new JArray();
                foreach (var c in t.GetComponents<Component>())
                {
                    if (c == null || c is Transform)
                    {
                        continue;
                    }
                    string type = c.GetType().FullName;
                    types.Add(type);
                    if (type.Contains("PhysBone") || type.Contains("VRCAvatarDescriptor") || type.Contains("ModularAvatar"))
                    {
                        components.Add(new JObject
                        {
                            ["node"] = index[t],
                            ["type"] = type,
                            ["enabled"] = !(c is Behaviour) || ((Behaviour)c).enabled,
                            ["data"] = JObject.Parse(EditorJsonUtility.ToJson(c)),
                        });
                    }
                }
                nodes.Add(new JObject
                {
                    ["name"] = t.name,
                    ["path"] = AnimationUtility.CalculateTransformPath(t, root.transform),
                    ["parent"] = t == root.transform ? -1 : index[t.parent],
                    ["instance_id"] = t.GetInstanceID(),
                    ["active"] = t.gameObject.activeInHierarchy,
                    ["local_position"] = V(t.localPosition),
                    ["local_rotation"] = Q(t.localRotation),
                    ["local_scale"] = V(t.localScale),
                    ["matrix"] = M(toRoot * t.localToWorldMatrix),
                    ["components"] = types,
                });
            }
            profile["nodes"] = nodes;
            profile["components"] = components;

            // Humanoid mapping and the avatar asset's own rest pose.
            var animator = root.GetComponent<Animator>();
            if (animator != null && animator.avatar != null && animator.avatar.isHuman)
            {
                var description = animator.avatar.humanDescription;
                var human = new JObject();
                foreach (var bone in description.human)
                {
                    human[bone.humanName] = bone.boneName;
                }
                profile["humanoid"] = human;
                var skeleton = new JArray();
                foreach (var bone in description.skeleton)
                {
                    skeleton.Add(new JObject { ["name"] = bone.name, ["position"] = V(bone.position), ["rotation"] = Q(bone.rotation), ["scale"] = V(bone.scale) });
                }
                profile["avatar_skeleton"] = skeleton;
                profile["avatar_asset"] = AssetDatabase.GetAssetPath(animator.avatar);
            }

            // Meshes.
            var materials = new Dictionary<Material, string>();
            var meshes = new JArray();
            int meshIndex = 0;
            foreach (var smr in root.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                var mesh = smr.sharedMesh;
                if (mesh == null)
                {
                    continue;
                }
                string folder = meshIndex.ToString("00") + "_" + Safe(smr.name);
                meshIndex++;
                var entry = new JObject
                {
                    ["name"] = smr.name,
                    ["node"] = index[smr.transform],
                    ["folder"] = folder,
                    ["active"] = smr.gameObject.activeInHierarchy && smr.enabled,
                    ["mesh_asset"] = AssetDatabase.GetAssetPath(mesh),
                    ["mesh_name"] = mesh.name,
                    ["vertices"] = mesh.vertexCount,
                    ["root_bone"] = smr.rootBone != null && index.ContainsKey(smr.rootBone) ? index[smr.rootBone] : -1,
                    ["bones"] = new JArray(smr.bones.Select(b => b != null && index.ContainsKey(b) ? index[b] : -1)),
                    ["renderer_matrix"] = M(toRoot * smr.transform.localToWorldMatrix),
                    ["materials"] = new JArray(smr.sharedMaterials.Select(m => MaterialKey(m, materials))),
                };
                var shapes = new JArray();
                for (int s = 0; s < mesh.blendShapeCount; s++)
                {
                    shapes.Add(new JObject { ["name"] = mesh.GetBlendShapeName(s), ["weight"] = smr.GetBlendShapeWeight(s) });
                }
                entry["shapes"] = shapes;
                try
                {
                    WriteMesh(smr, mesh, Path.Combine(output, folder), toRoot, entry);
                }
                catch (Exception e)
                {
                    entry["error"] = e.Message;
                }
                meshes.Add(entry);
            }
            profile["meshes"] = meshes;

            var materialList = new JObject();
            foreach (var pair in materials)
            {
                materialList[pair.Value] = DescribeMaterial(pair.Key);
            }
            profile["materials"] = materialList;

            File.WriteAllText(Path.Combine(output, "profile.json"), profile.ToString());
        }

        private static void WriteMesh(SkinnedMeshRenderer smr, Mesh mesh, string folder, Matrix4x4 toRoot, JObject entry)
        {
            Directory.CreateDirectory(folder);
            var positions = mesh.vertices;
            WriteVectors(Path.Combine(folder, "positions.f32"), positions);
            WriteVectors(Path.Combine(folder, "normals.f32"), mesh.normals);
            var uv = mesh.uv;
            var uvData = new float[uv.Length * 2];
            for (int i = 0; i < uv.Length; i++)
            {
                uvData[i * 2] = uv[i].x;
                uvData[i * 2 + 1] = uv[i].y;
            }
            WriteFloats(Path.Combine(folder, "uv0.f32"), uvData);

            var weights = mesh.boneWeights;
            var boneIndices = new int[weights.Length * 4];
            var boneWeights = new float[weights.Length * 4];
            for (int i = 0; i < weights.Length; i++)
            {
                var w = weights[i];
                boneIndices[i * 4] = w.boneIndex0; boneIndices[i * 4 + 1] = w.boneIndex1; boneIndices[i * 4 + 2] = w.boneIndex2; boneIndices[i * 4 + 3] = w.boneIndex3;
                boneWeights[i * 4] = w.weight0; boneWeights[i * 4 + 1] = w.weight1; boneWeights[i * 4 + 2] = w.weight2; boneWeights[i * 4 + 3] = w.weight3;
            }
            WriteInts(Path.Combine(folder, "bone_indices.i32"), boneIndices);
            WriteFloats(Path.Combine(folder, "bone_weights.f32"), boneWeights);

            var bind = mesh.bindposes;
            var bindData = new float[bind.Length * 16];
            for (int i = 0; i < bind.Length; i++)
            {
                for (int k = 0; k < 16; k++)
                {
                    bindData[i * 16 + k] = bind[i][k / 4, k % 4];  // row-major
                }
            }
            WriteFloats(Path.Combine(folder, "bindposes.f32"), bindData);

            var submeshes = new JArray();
            for (int s = 0; s < mesh.subMeshCount; s++)
            {
                var triangles = mesh.GetTriangles(s);
                WriteInts(Path.Combine(folder, "submesh_" + s + ".i32"), triangles);
                submeshes.Add(triangles.Length / 3);
            }
            entry["submesh_triangles"] = submeshes;

            // The mesh as it is now: current blend shape weights and pose, in avatar-root space.
            var baked = new Mesh();
            smr.BakeMesh(baked, true);
            var place = toRoot * Matrix4x4.TRS(smr.transform.position, smr.transform.rotation, Vector3.one);
            var bakedPositions = baked.vertices;
            var bakedNormals = baked.normals;
            for (int i = 0; i < bakedPositions.Length; i++)
            {
                bakedPositions[i] = place.MultiplyPoint3x4(bakedPositions[i]);
            }
            for (int i = 0; i < bakedNormals.Length; i++)
            {
                bakedNormals[i] = place.MultiplyVector(bakedNormals[i]).normalized;
            }
            WriteVectors(Path.Combine(folder, "baked_positions.f32"), bakedPositions);
            WriteVectors(Path.Combine(folder, "baked_normals.f32"), bakedNormals);
            UnityEngine.Object.DestroyImmediate(baked);

            // Blend shape offsets (last frame), for meshes with a modest number of shapes.
            if (mesh.blendShapeCount > 0 && mesh.blendShapeCount <= 120)
            {
                var deltas = new Vector3[mesh.vertexCount];
                var scratchNormals = new Vector3[mesh.vertexCount];
                var scratchTangents = new Vector3[mesh.vertexCount];
                for (int s = 0; s < mesh.blendShapeCount; s++)
                {
                    mesh.GetBlendShapeFrameVertices(s, mesh.GetBlendShapeFrameCount(s) - 1, deltas, scratchNormals, scratchTangents);
                    WriteVectors(Path.Combine(folder, "shape_" + s.ToString("000") + ".f32"), deltas);
                }
                entry["shape_deltas"] = true;
            }
        }

        private static string MaterialKey(Material material, Dictionary<Material, string> known)
        {
            if (material == null)
            {
                return null;
            }
            string key;
            if (!known.TryGetValue(material, out key))
            {
                key = known.Count.ToString("00") + "_" + material.name;
                known[material] = key;
            }
            return key;
        }

        private static JObject DescribeMaterial(Material material)
        {
            var shader = material.shader;
            var properties = new JObject();
            int count = ShaderUtil.GetPropertyCount(shader);
            for (int i = 0; i < count; i++)
            {
                string name = ShaderUtil.GetPropertyName(shader, i);
                switch (ShaderUtil.GetPropertyType(shader, i))
                {
                    case ShaderUtil.ShaderPropertyType.Color:
                        var c = material.GetColor(name);
                        properties[name] = new JObject { ["type"] = "color", ["value"] = new JArray(c.r, c.g, c.b, c.a) };
                        break;
                    case ShaderUtil.ShaderPropertyType.Vector:
                        var v = material.GetVector(name);
                        properties[name] = new JObject { ["type"] = "vector", ["value"] = new JArray(v.x, v.y, v.z, v.w) };
                        break;
                    case ShaderUtil.ShaderPropertyType.Float:
                    case ShaderUtil.ShaderPropertyType.Range:
                        properties[name] = new JObject { ["type"] = "float", ["value"] = material.GetFloat(name) };
                        break;
                    case ShaderUtil.ShaderPropertyType.TexEnv:
                        var texture = material.GetTexture(name);
                        string path = texture != null ? AssetDatabase.GetAssetPath(texture) : null;
                        properties[name] = new JObject
                        {
                            ["type"] = "texture",
                            ["path"] = path,
                            ["guid"] = string.IsNullOrEmpty(path) ? null : AssetDatabase.AssetPathToGUID(path),
                            ["size"] = texture != null ? new JArray(texture.width, texture.height) : null,
                        };
                        break;
                }
            }
            return new JObject
            {
                ["name"] = material.name,
                ["asset"] = AssetDatabase.GetAssetPath(material),
                ["shader"] = shader.name,
                ["shader_asset"] = AssetDatabase.GetAssetPath(shader),
                ["render_queue"] = material.renderQueue,
                ["keywords"] = new JArray(material.shaderKeywords),
                ["properties"] = properties,
            };
        }

        private static string Safe(string name)
        {
            var chars = name.Select(ch => char.IsLetterOrDigit(ch) || ch == '_' || ch == '-' ? ch : '_').ToArray();
            return new string(chars);
        }

        private static JArray V(Vector3 v) { return new JArray(v.x, v.y, v.z); }

        private static JArray Q(Quaternion q) { return new JArray(q.x, q.y, q.z, q.w); }

        private static JArray M(Matrix4x4 m)
        {
            var a = new JArray();
            for (int k = 0; k < 16; k++)
            {
                a.Add(m[k / 4, k % 4]);  // row-major
            }
            return a;
        }

        private static void WriteVectors(string path, Vector3[] vectors)
        {
            var data = new float[vectors.Length * 3];
            for (int i = 0; i < vectors.Length; i++)
            {
                data[i * 3] = vectors[i].x;
                data[i * 3 + 1] = vectors[i].y;
                data[i * 3 + 2] = vectors[i].z;
            }
            WriteFloats(path, data);
        }

        private static void WriteFloats(string path, float[] data)
        {
            var bytes = new byte[data.Length * 4];
            Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
            File.WriteAllBytes(path, bytes);
        }

        private static void WriteInts(string path, int[] data)
        {
            var bytes = new byte[data.Length * 4];
            Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
            File.WriteAllBytes(path, bytes);
        }
    }
}
#endif
