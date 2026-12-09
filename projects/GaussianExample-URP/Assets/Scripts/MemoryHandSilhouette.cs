using System.Collections.Generic;
using UnityEngine;
using UnityEngine.XR.Hands;

/// <summary>
/// Instantiates the anatomical XR Hands skinned 3D meshes and renders them with
/// the Meta Quest style translucent charcoal silhouette, soft light rim, and
/// smooth wrist fade during Passthrough Mixed Reality.
/// </summary>
public class MemoryHandSilhouette : MonoBehaviour
{
    [Header("References")]
    [SerializeField] private MixedRealityPassthroughSetup passthroughSetup;
    [SerializeField] private Transform xrOrigin;

    [Header("Visibility")]
    [SerializeField] private bool onlyInPassthrough = false;
    [SerializeField] private float fadeSpeed = 10f;

    [Header("Visual Style (Meta Quest Silhouette)")]
    [SerializeField] private Color rimColor = new Color(0.88f, 0.88f, 0.90f, 0.85f);
    [SerializeField] private Color fillColor = new Color(0.08f, 0.08f, 0.09f, 0.62f);
    [SerializeField, Range(0.5f, 8f)] private float rimPower = 3.2f;

    [Header("Wrist Fade (Meters from Wrist Joint)")]
    [SerializeField] private float wristFadeStart = -0.015f;
    [SerializeField] private float wristFadeEnd = 0.065f;

    private sealed class HandMeshInstance
    {
        public GameObject root;
        public SkinnedMeshRenderer[] renderers;
        public Material material;
        public float currentAlpha;
    }

    private static readonly int s_RimColorId = Shader.PropertyToID("_RimColor");
    private static readonly int s_FillColorId = Shader.PropertyToID("_FillColor");
    private static readonly int s_RimPowerId = Shader.PropertyToID("_RimPower");
    private static readonly int s_OpacityId = Shader.PropertyToID("_Opacity");
    private static readonly int s_WristPosWsId = Shader.PropertyToID("_WristPosWS");
    private static readonly int s_WristDirWsId = Shader.PropertyToID("_WristDirWS");
    private static readonly int s_WristFadeStartId = Shader.PropertyToID("_WristFadeStart");
    private static readonly int s_WristFadeEndId = Shader.PropertyToID("_WristFadeEnd");

    private static readonly List<XRHandSubsystem> s_HandSubsystems = new();
    private XRHandSubsystem handSubsystem;

    private HandMeshInstance leftHandInstance;
    private HandMeshInstance rightHandInstance;

    private void Awake()
    {
        if (passthroughSetup == null)
            passthroughSetup = FindFirstObjectByType<MixedRealityPassthroughSetup>(FindObjectsInactive.Include);

        if (xrOrigin == null)
        {
            if (Camera.main != null && Camera.main.transform.parent != null)
            {
                xrOrigin = Camera.main.transform.parent;
            }
            else
            {
                GameObject rig = GameObject.Find("XR Origin (XR Rig)");
                if (rig != null)
                    xrOrigin = rig.transform;
            }
        }

        Shader shader = Shader.Find("GlimpseOfAMemory/HandSilhouette");
        if (shader == null)
            shader = Resources.Load<Shader>("HandSilhouette");
        if (shader == null)
            shader = Shader.Find("Universal Render Pipeline/Unlit");

        if (shader == null)
        {
            Debug.LogWarning("MemoryHandSilhouette: HandSilhouette shader not found.", this);
            enabled = false;
            return;
        }

        Transform parentSpace = xrOrigin != null ? xrOrigin : transform;
        leftHandInstance = SpawnHandMesh("Hands/Left Hand Tracking", parentSpace, shader);
        rightHandInstance = SpawnHandMesh("Hands/Right Hand Tracking", parentSpace, shader);
    }

    private void OnDestroy()
    {
        DestroyHandInstance(leftHandInstance);
        DestroyHandInstance(rightHandInstance);
    }

    private void Update()
    {
        if (handSubsystem == null || !handSubsystem.running)
        {
            s_HandSubsystems.Clear();
            SubsystemManager.GetSubsystems(s_HandSubsystems);
            handSubsystem = s_HandSubsystems.Count > 0 ? s_HandSubsystems[0] : null;
        }

        bool modeAllows = !onlyInPassthrough ||
                          passthroughSetup == null ||
                          passthroughSetup.CurrentMode == MixedRealityPassthroughSetup.EnvironmentMode.Passthrough;

        if (handSubsystem == null || !handSubsystem.running)
        {
            UpdateHandVisual(default, leftHandInstance, false);
            UpdateHandVisual(default, rightHandInstance, false);
            return;
        }

        UpdateHandVisual(handSubsystem.leftHand, leftHandInstance, modeAllows && handSubsystem.leftHand.isTracked);
        UpdateHandVisual(handSubsystem.rightHand, rightHandInstance, modeAllows && handSubsystem.rightHand.isTracked);
    }

    private HandMeshInstance SpawnHandMesh(string resourcePath, Transform parentSpace, Shader shader)
    {
        GameObject prefab = Resources.Load<GameObject>(resourcePath);
        if (prefab == null)
        {
            Debug.LogWarning($"MemoryHandSilhouette: Missing hand prefab at Resources/{resourcePath}.", this);
            return null;
        }

        GameObject instanceGo = Instantiate(prefab, parentSpace, false);
        instanceGo.name = prefab.name + " (Silhouette)";

        // Let MemoryHandSilhouette smoothly fade visibility via shader _Opacity rather than abrupt toggles.
        XRHandMeshController meshCtrl = instanceGo.GetComponent<XRHandMeshController>();
        if (meshCtrl != null)
            meshCtrl.enabled = false;

        Material mat = new Material(shader);
        mat.SetColor(s_RimColorId, rimColor);
        mat.SetColor(s_FillColorId, fillColor);
        mat.SetFloat(s_RimPowerId, rimPower);
        mat.SetFloat(s_OpacityId, 0f);
        mat.SetVector(s_WristDirWsId, Vector4.zero);
        mat.SetFloat(s_WristFadeStartId, wristFadeStart);
        mat.SetFloat(s_WristFadeEndId, wristFadeEnd);

        SkinnedMeshRenderer[] renderers = instanceGo.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        for (int i = 0; i < renderers.Length; i++)
        {
            renderers[i].sharedMaterial = mat;
            renderers[i].shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            renderers[i].receiveShadows = false;
            renderers[i].updateWhenOffscreen = true;
            renderers[i].enabled = false;
        }

        return new HandMeshInstance
        {
            root = instanceGo,
            renderers = renderers,
            material = mat,
            currentAlpha = 0f
        };
    }

    private static void DestroyHandInstance(HandMeshInstance instance)
    {
        if (instance == null)
            return;
        if (instance.root != null)
            Destroy(instance.root);
        if (instance.material != null)
            Destroy(instance.material);
    }

    private void UpdateHandVisual(XRHand hand, HandMeshInstance instance, bool shouldShow)
    {
        if (instance == null || instance.material == null)
            return;

        float targetAlpha = shouldShow ? 1f : 0f;
        instance.currentAlpha = Mathf.Lerp(instance.currentAlpha, targetAlpha, 1f - Mathf.Exp(-fadeSpeed * Time.deltaTime));

        bool visible = instance.currentAlpha > 0.01f || shouldShow;
        if (instance.renderers != null)
        {
            for (int i = 0; i < instance.renderers.Length; i++)
            {
                if (instance.renderers[i] != null && instance.renderers[i].enabled != visible)
                    instance.renderers[i].enabled = visible;
            }
        }

        Material mat = instance.material;
        mat.SetColor(s_RimColorId, rimColor);
        mat.SetColor(s_FillColorId, fillColor);
        mat.SetFloat(s_RimPowerId, rimPower);
        mat.SetFloat(s_OpacityId, instance.currentAlpha);
        mat.SetFloat(s_WristFadeStartId, wristFadeStart);
        mat.SetFloat(s_WristFadeEndId, wristFadeEnd);

        if (shouldShow)
        {
            XRHandJoint wrist = hand.GetJoint(XRHandJointID.Wrist);
            XRHandJoint palm = hand.GetJoint(XRHandJointID.Palm);
            if (wrist.TryGetPose(out Pose wristPose) && palm.TryGetPose(out Pose palmPose))
            {
                Vector3 wristWorld = ToWorldPos(wristPose.position);
                Vector3 palmWorld = ToWorldPos(palmPose.position);
                Vector3 dir = palmWorld - wristWorld;
                if (dir.sqrMagnitude > 0.00001f)
                {
                    dir.Normalize();
                    mat.SetVector(s_WristPosWsId, new Vector4(wristWorld.x, wristWorld.y, wristWorld.z, 1f));
                    mat.SetVector(s_WristDirWsId, new Vector4(dir.x, dir.y, dir.z, 1f));
                    return;
                }
            }
        }

        mat.SetVector(s_WristDirWsId, Vector4.zero);
    }

    private Vector3 ToWorldPos(Vector3 localPos)
    {
        return xrOrigin != null ? xrOrigin.TransformPoint(localPos) : localPos;
    }
}
